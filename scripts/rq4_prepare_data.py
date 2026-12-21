"""RQ4 data: the independent holdout set and the ID-overlap check (rule fixed in RQ4_EXPERIMENT_PLAN.md, section 2).

holdout = every COCO val2017 image with >= 1 non-crowd annotation that is NOT in splits.json eval / finetune / calib
          (no sampling). Sharp PNGs are written exactly like scripts/make_datasets.py did for eval1000
          (cv2.imread of the JPEG, cv2.imwrite PNG); the annotation JSON keeps every annotation of those images
          (crowd included; COCOeval ignores crowd regions), like instances_eval1000.json.
Outputs: experiments/rq4/data/holdout791/sharp/*.png, experiments/rq4/data/instances_holdout791.json,
         experiments/rq4/data/id_check.json
"""
import json
import os

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'experiments', 'data')
OUT = os.path.join(ROOT, 'experiments', 'rq4', 'data')


def main():
    sp = json.load(open(os.path.join(DATA, 'splits.json')))
    ann = json.load(open(os.path.join(DATA, 'coco', 'annotations', 'instances_val2017.json')))
    n_boxes = {}
    for x in ann['annotations']:
        if not x['iscrowd']:
            n_boxes[x['image_id']] = n_boxes.get(x['image_id'], 0) + 1
    used = {k: set(sp[k]) for k in ('eval', 'finetune', 'calib')}
    hold = sorted(i for i in (im['id'] for im in ann['images'])
                  if n_boxes.get(i, 0) > 0 and not any(i in u for u in used.values()))
    sets = dict(used, holdout=set(hold))
    overlaps = {f'{a}&{b}': len(sets[a] & sets[b]) for a in sets for b in sets if a < b}
    assert all(v == 0 for v in overlaps.values()), overlaps
    os.makedirs(os.path.join(OUT, f'holdout{len(hold)}', 'sharp'), exist_ok=True)
    id2file = {im['id']: im['file_name'] for im in ann['images']}
    for i in hold:
        dst = os.path.join(OUT, f'holdout{len(hold)}', 'sharp', os.path.splitext(id2file[i])[0] + '.png')
        if not os.path.exists(dst):
            img = cv2.imread(os.path.join(DATA, 'coco', 'val2017', id2file[i]), cv2.IMREAD_COLOR)
            assert img is not None, id2file[i]
            cv2.imwrite(dst, img)
    keep = set(hold)
    sub = dict(info=ann.get('info', {}), licenses=ann.get('licenses', []), categories=ann['categories'],
               images=[im for im in ann['images'] if im['id'] in keep],
               annotations=[x for x in ann['annotations'] if x['image_id'] in keep])
    json.dump(sub, open(os.path.join(OUT, f'instances_holdout{len(hold)}.json'), 'w'))
    rep = dict(rule='val2017 images with >=1 non-crowd annotation not in splits.json eval/finetune/calib (all of them)',
               n_holdout=len(hold), n_annotations=len(sub['annotations']),
               n_noncrowd=sum(1 for x in sub['annotations'] if not x['iscrowd']),
               sizes={k: len(v) for k, v in sets.items()}, overlaps=overlaps,
               calib_ids_used_for_compound_calibration=sorted(used['calib']))
    json.dump(rep, open(os.path.join(OUT, 'id_check.json'), 'w'), indent=1)
    print({k: v for k, v in rep.items() if k != 'calib_ids_used_for_compound_calibration'})


if __name__ == '__main__':
    main()
