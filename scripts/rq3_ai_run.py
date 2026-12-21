"""RQ3: run the same directional-blur experiment on AI-edited images (kept apart from the COCO results).

  python scripts/rq3_ai_run.py                 # AI images in ai_image_candidates/annotations/ai_annotations.json
  python scripts/rq3_ai_run.py --all           # all 12 blur conditions instead of 21 px 0 / 90 deg
  python scripts/rq3_ai_run.py --pipeline_test # runs on the UNEDITED source images with their COCO annotations and
                                               # checks that every object outcome equals the main COCO experiment
The images are staged as <id>.png with a COCO json (evaluate.py's input format), then scripts/evaluate.py is called
unchanged (same blur kernels, DeblurGAN-v2 train-mode BN, YOLO11n imgsz 640 / conf 0.001 / NMS 0.7 / max_det 300,
seed 0) and the objects are matched with rq3_common.match_objects (IoU 0.5, conf 0.25, same class, one-to-one).
Output: experiments/rq3/ai_images/<ai|pipeline_test>/{staging/, predictions/, object_level.csv, run_log.txt}
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import ANGLES, DATA, LENGTHS, OUT, ROOT, cond_name, match_objects  # noqa: E402

AI = os.path.join(OUT, 'ai_image_candidates')
METHODS = {'none': [], 'v2_mobilenet': ['--g_name', 'fpn_mobilenet', '--weights', 'weights/fpn_mobilenet.h5'],
           'v2_inception': ['--g_name', 'fpn_inception', '--weights', 'weights/fpn_inception.h5']}


def stage(ann, out, test):
    st = os.path.join(out, 'staging')
    shutil.rmtree(st, ignore_errors=True)
    os.makedirs(os.path.join(st, 'sharp'))
    d = json.load(open(ann))
    for img in d['images']:
        src = os.path.join(DATA, 'sharp', f'{img["id"]:012d}.png') if test else os.path.join(AI, img['file_name'])
        dst = os.path.join(st, 'sharp', f'{img["id"]:012d}.png')
        if src.endswith('.png'):
            shutil.copy(src, dst)
        else:  # convert once to PNG (lossless from here on)
            import cv2
            cv2.imwrite(dst, cv2.imread(src))
    json.dump(d, open(os.path.join(st, 'annotations.json'), 'w'))
    return st, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pipeline_test', action='store_true')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    name = 'pipeline_test' if a.pipeline_test else 'ai'
    out = os.path.join(OUT, 'ai_images', name)
    ann = os.path.join(AI, 'annotations', 'source_annotations.json' if a.pipeline_test else 'ai_annotations.json')
    if not os.path.exists(ann):
        print(f'{ann} does not exist: no AI-edited images have been annotated yet, nothing to run.')
        return
    os.makedirs(out, exist_ok=True)
    st, d = stage(ann, out, a.pipeline_test)
    conds = [cond_name(g, L) for L in (LENGTHS if a.all else [21]) for g in (ANGLES if a.all else [0, 90])]
    log = open(os.path.join(out, 'run_log.txt'), 'a')
    for tag, extra in METHODS.items():
        cmd = [sys.executable, 'scripts/evaluate.py', '--model_tag', tag, *extra, '--data', st, '--ann',
               os.path.join(st, 'annotations.json'), '--out', os.path.join(out, 'predictions'), '--no_save_restored',
               '--conditions', *((['sharp'] if tag == 'none' else []) + conds)]
        log.write(' '.join(cmd) + '\n')
        log.flush()
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
    from pycocotools.coco import COCO
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(os.path.join(st, 'annotations.json'))
    rows = []
    for tag in METHODS:
        for c in (['sharp'] if tag == 'none' else []) + conds:
            dets = json.load(open(os.path.join(out, 'predictions', 'detections', f'{tag}__{c}.json')))
            for aid, (det, iou, conf, best) in match_objects(coco, dets).items():
                g = coco.anns[aid]
                rows.append(dict(method=tag, condition=c, annotation_id=aid, image_id=g['image_id'],
                                 category_id=g['category_id'], bbox_w=g['bbox'][2], bbox_h=g['bbox'][3],
                                 aspect_ratio=g['bbox'][2] / g['bbox'][3], detected=det, matched_iou=iou,
                                 matched_confidence=conf, best_conf_iou50=best,
                                 edited_object=g.get('edited_object', '')))
    ol = pd.DataFrame(rows)
    ol.to_csv(os.path.join(out, 'object_level.csv'), index=False)
    print(f'{name}: {ol.image_id.nunique()} images, {ol.annotation_id.nunique()} objects, '
          f'{ol.groupby(["method", "condition"]).ngroups} runs -> {out}')
    if a.pipeline_test:
        main_ol = pd.read_csv(os.path.join(OUT, 'object_level', 'object_level.csv'), low_memory=False,
                              usecols=['method', 'condition', 'annotation_id', 'detected', 'sharp_detected'])
        m = ol[ol.condition != 'sharp'][['method', 'condition', 'annotation_id', 'detected']].merge(
            main_ol[['method', 'condition', 'annotation_id', 'detected']], on=['method', 'condition', 'annotation_id'],
            suffixes=('_test', '_main'))
        s = ol[ol.condition == 'sharp'][['annotation_id', 'detected']].merge(
            main_ol.drop_duplicates('annotation_id')[['annotation_id', 'sharp_detected']], on='annotation_id')
        res = dict(rows_compared=len(m), rows_equal=int((m.detected_test == m.detected_main).sum()),
                   sharp_rows=len(s), sharp_equal=int((s.detected == s.sharp_detected).sum()))
        res['all_equal'] = res['rows_compared'] == res['rows_equal'] and res['sharp_rows'] == res['sharp_equal'] \
            and res['rows_compared'] > 0
        json.dump(res, open(os.path.join(out, 'pipeline_check.json'), 'w'), indent=1)
        print('pipeline test vs main COCO experiment:', res)


if __name__ == '__main__':
    main()
