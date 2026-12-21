"""RQ3 AI-edited images: GT box input / check tool (no AI image is created here).

  draw  : python scripts/rq3_ai_annotate.py draw --image experiments/rq3/ai_image_candidates/edited/person/X.png \
              --category person [--source_image_id 12345 --edit_target lying --generator "..." --prompt "..."]
          opens an OpenCV window (needs a display): drag a box, ENTER/SPACE to accept, 'c' to cancel; repeat for
          every object of a COCO class that is visible (ESC ends). Appends to annotations/ai_annotations.json.
  check : python scripts/rq3_ai_annotate.py check
          validates annotations/ai_annotations.json (files exist, sizes match, boxes inside the image and > 1 px,
          known category ids, unique ids, every image has >= 1 box) and writes overlays to annotations/preview/.
A JSON exported from CVAT / LabelMe (COCO format) can be saved as annotations/ai_annotations.json instead of 'draw';
'check' then validates it the same way. Image ids of AI images start at 900000001 (never a COCO id).
"""
import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import OUT, load_coco  # noqa: E402

AI = os.path.join(OUT, 'ai_image_candidates')
ANN = os.path.join(AI, 'annotations', 'ai_annotations.json')


def load():
    if os.path.exists(ANN):
        return json.load(open(ANN))
    coco = load_coco()
    return dict(info=dict(description='RQ3 AI-edited images, GT drawn on the edited image'), images=[],
                annotations=[], categories=coco.loadCats(coco.getCatIds()))


def draw(a):
    d = load()
    cats = {c['name']: c['id'] for c in d['categories']}
    rel = os.path.relpath(os.path.abspath(a.image), AI)
    im = cv2.imread(a.image)
    if im is None:
        sys.exit(f'cannot read {a.image}')
    img = next((i for i in d['images'] if i['file_name'] == rel), None)
    if img is None:
        img = dict(id=max([i['id'] for i in d['images']], default=900000000) + 1, file_name=rel,
                   width=im.shape[1], height=im.shape[0], source_image_id=a.source_image_id,
                   edit_target=a.edit_target, generator=a.generator, prompt=a.prompt, seed=a.seed,
                   annotator=a.annotator)
        d['images'].append(img)
    cat = a.category
    while True:
        x, y, w, h = cv2.selectROI(f'{cat}: drag box, ENTER = accept, c = cancel, ESC after cancel = quit', im,
                                   showCrosshair=True)
        if w == 0 or h == 0:
            break
        d['annotations'].append(dict(id=max([b['id'] for b in d['annotations']], default=0) + 1,
                                     image_id=img['id'], category_id=cats[cat], bbox=[float(x), float(y),
                                                                                       float(w), float(h)],
                                     area=float(w * h), iscrowd=0, edited_object=a.edited_object))
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 2)
        nxt = input('next category name (ENTER = same, q = quit): ').strip()
        if nxt == 'q':
            break
        if nxt:
            cat = nxt
    cv2.destroyAllWindows()
    json.dump(d, open(ANN, 'w'), indent=1, ensure_ascii=False)
    print(f'saved {ANN}: {len(d["images"])} images, {len(d["annotations"])} boxes')


def check(_):
    if not os.path.exists(ANN):
        print(f'no {ANN} yet: there are no AI-edited images / annotations (nothing to check).')
        return 0
    d = json.load(open(ANN))
    coco_cats = {c['id'] for c in load_coco().loadCats(load_coco().getCatIds())}
    errs = []
    ids = [i['id'] for i in d['images']]
    if len(ids) != len(set(ids)):
        errs.append('duplicate image ids')
    if any(i < 900000000 for i in ids):
        errs.append('AI image ids must be >= 900000001 (never a COCO id)')
    if len({b['id'] for b in d['annotations']}) != len(d['annotations']):
        errs.append('duplicate annotation ids')
    os.makedirs(os.path.join(AI, 'annotations', 'preview'), exist_ok=True)
    for img in d['images']:
        p = os.path.join(AI, img['file_name'])
        im = cv2.imread(p)
        if im is None:
            errs.append(f'missing image {p}')
            continue
        if (im.shape[1], im.shape[0]) != (img['width'], img['height']):
            errs.append(f'{p}: size {im.shape[1]}x{im.shape[0]} != json {img["width"]}x{img["height"]}')
        boxes = [b for b in d['annotations'] if b['image_id'] == img['id']]
        if not boxes:
            errs.append(f'{p}: no boxes')
        for b in boxes:
            x, y, w, h = b['bbox']
            if b['category_id'] not in coco_cats:
                errs.append(f'ann {b["id"]}: unknown category {b["category_id"]}')
            if w <= 1 or h <= 1 or x < 0 or y < 0 or x + w > img['width'] + 0.5 or y + h > img['height'] + 0.5:
                errs.append(f'ann {b["id"]}: box {b["bbox"]} outside image or too small')
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 255), 2)
        cv2.imwrite(os.path.join(AI, 'annotations', 'preview', f'{img["id"]}.png'), im)
    print(f'{len(d["images"])} images, {len(d["annotations"])} boxes, {len(errs)} problems')
    for e in errs:
        print('  -', e)
    return 1 if errs else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('draw')
    p.add_argument('--image', required=True)
    p.add_argument('--category', required=True)
    p.add_argument('--source_image_id', type=int)
    p.add_argument('--edit_target', default='')
    p.add_argument('--generator', default='')
    p.add_argument('--prompt', default='')
    p.add_argument('--seed', default='')
    p.add_argument('--annotator', default='')
    p.add_argument('--edited_object', action='store_true', help='this box is the edited (flipped) object')
    sp.add_parser('check')
    a = ap.parse_args()
    sys.exit(draw(a) if a.cmd == 'draw' else check(a))


if __name__ == '__main__':
    main()
