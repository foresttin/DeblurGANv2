"""RQ3 STEP 7 (preparation only): candidate COCO images for AI-edited 'same object, flipped shape' data.

No AI image is generated here and no result is invented: this script only selects source images by fixed rules,
copies them, writes their COCO annotations, editing prompts, an empty folder for the edited images and an
annotation template. Edited images are added by a person later; scripts/rq3_ai_annotate.py checks / draws their
GT boxes and scripts/rq3_ai_run.py runs the same directional experiment on them, in a separate output folder.

Selection (per class, at most 10 images, deterministic):
  non-crowd instance of the class, detected by YOLO11n on the sharp image (so a later miss is caused by the
  edit / blur, not by the object being undetectable), both box sides >= 64 px, box at least 2 px away from the
  image border (not truncated), the largest instance of that class in the image and at least twice the area of any
  other instance of the class (one clear subject to edit). Sorted by annotation area (largest first).
  person: vertical-type boxes (AR < 0.8, e.g. standing) -> edit target: lying / horizontal pose
  bottle: vertical-type boxes (AR < 0.8, upright)        -> edit target: lying on its side
  bus   : both types; horizontal-type (side view, AR > 1.25) -> front view; vertical/square-type (AR <= 1.25: front or 3/4 view, chosen by box shape only) -> side view
Output: experiments/rq3/ai_image_candidates/
"""
import json
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import DATA, OUT, load_coco  # noqa: E402

AI = os.path.join(OUT, 'ai_image_candidates')
MAX_PER_CLASS = 10

PROMPTS = {
    'person': dict(
        target='lying',
        en='Edit this photo so that the highlighted person is lying down horizontally on the ground (full body '
           'visible, same clothing, same identity, same size in the frame). Keep the camera position, lens, '
           'lighting, background and every other object unchanged. Photorealistic, no motion blur, no added text.',
        ko='표시된 사람이 바닥에 수평으로 누워 있도록 사진을 편집하세요(전신이 보이고, 옷과 인물은 같고, 화면 속 크기도 '
           '비슷하게). 카메라 위치, 렌즈, 조명, 배경, 다른 물체는 그대로 두세요. 사실적인 사진, 모션 블러 없음, 글자 추가 금지.'),
    'bottle': dict(
        target='lying',
        en='Edit this photo so that the highlighted bottle lies on its side (horizontal), same bottle, same label, '
           'same size. Keep the camera, lighting, background and all other objects unchanged. Photorealistic, '
           'no motion blur.',
        ko='표시된 병이 옆으로 눕혀진(가로) 상태가 되도록 편집하세요. 같은 병, 같은 라벨, 비슷한 크기. 카메라, 조명, 배경, '
           '다른 물체는 그대로. 사실적인 사진, 모션 블러 없음.'),
    'bus_side': dict(
        target='front_view',
        en='Edit this photo so that the highlighted bus is seen from the front (front view, facing the camera), '
           'same bus colours and markings, similar height in the frame. Keep the street, lighting and all other '
           'objects unchanged. Photorealistic, no motion blur.',
        ko='표시된 버스가 정면(카메라를 향함)으로 보이도록 편집하세요. 같은 색과 표식, 화면 속 높이는 비슷하게. 도로, 조명, '
           '다른 물체는 그대로. 사실적인 사진, 모션 블러 없음.'),
    'bus_front': dict(
        target='side_view',
        en='Edit this photo so that the highlighted bus is seen from the side (full side view, long horizontal '
           'body), same bus colours and markings, similar height in the frame. Keep the street, lighting and all '
           'other objects unchanged. Photorealistic, no motion blur.',
        ko='표시된 버스가 옆면(길게 가로로 보이는 측면)으로 보이도록 편집하세요. 같은 색과 표식, 화면 속 높이는 비슷하게. '
           '도로, 조명, 다른 물체는 그대로. 사실적인 사진, 모션 블러 없음.'),
}

README = """# RQ3 AI 편집 이미지 후보 (준비 단계: 아직 AI 이미지 없음)

이 폴더는 **COCO 실험과 분리된** AI 편집 데이터용입니다. 여기 있는 것은 원본 COCO 후보 이미지, 그 주석, 편집 프롬프트,
빈 결과 폴더뿐입니다. **AI 이미지와 그 결과는 아직 하나도 없습니다**(생성하거나 추정하지 않았습니다).

## 구성
- `candidates.csv`: 후보 객체 목록(선정 규칙은 `scripts/rq3_ai_candidates.py` 상단 설명). 클래스마다 최대 10장.
- `source/<class>/<image_id>.png`: 원본(eval1000의 sharp PNG). 편집 입력으로 씁니다.
- `source/<class>/<image_id>_box.png`: 편집할 객체를 표시한 확인용 이미지(편집 입력으로 쓰지 말 것).
- `annotations/source_annotations.json`: 후보 이미지들의 COCO 주석(원본 그대로).
- `prompts.csv`, `prompts.md`: 후보별 편집 프롬프트(영어/한국어).
- `edited/<class>/`: 편집된 AI 이미지를 넣는 곳(현재 비어 있음).
- `annotations/ai_annotations_template.json`: AI 이미지 GT 입력 형식(COCO 형식 + 생성 정보).

## 절차
1. `edited/<class>/<source_image_id>_<variant>.png` 이름으로 편집 이미지를 저장합니다(예: `000000012345_lying1.png`).
   사용한 도구·모델·버전·프롬프트·seed를 기록합니다.
2. GT 박스를 새로 그립니다(AI가 자세·위치·크기를 바꾸므로 원본 박스를 재사용하면 안 됩니다).
   - 화면이 있는 PC: `python scripts/rq3_ai_annotate.py draw --image edited/person/000000012345_lying1.png --category person`
     (OpenCV 창에서 박스를 드래그 → Enter. `annotations/ai_annotations.json`에 추가됨)
   - 또는 CVAT/LabelMe 등으로 COCO JSON을 만든 뒤 `annotations/ai_annotations.json`으로 저장.
   - 편집 이미지에 함께 보이는 다른 COCO 클래스 객체도 모두 주석해야 FP/TP 판정이 공정합니다.
3. 검사: `python scripts/rq3_ai_annotate.py check` → 박스 범위·클래스·파일 존재를 확인하고 `annotations/preview/`에 오버레이를 저장.
4. 실행: `python scripts/rq3_ai_run.py` → 같은 방향 블러(기본 21 px 0°/90°, `--all` 이면 12조건), 무복원/MobileNet/Inception,
   같은 YOLO 설정, 같은 매칭 규칙. 결과는 `experiments/rq3/ai_images/`에만 저장되고 COCO 결과와 섞이지 않습니다.

## 주의
- AI 편집은 자세뿐 아니라 질감·조명·배경도 바꿀 수 있습니다. 원본과 편집본의 차이를 '모양'만의 효과로 해석하지 말고,
  편집본 sharp 탐지 여부부터 확인하세요(sharp에서 못 찾으면 블러 비교에서 제외).
- 표본이 클래스당 10장 이하라 통계적 결론이 아니라 사례 연구(case study)로 보고합니다.
"""


def main():
    coco = load_coco()
    cats = {c['name']: c['id'] for c in coco.loadCats(coco.getCatIds())}
    objs = pd.read_csv(os.path.join(OUT, 'eda', 'objects.csv'))
    rows = []
    for cls in ('person', 'bus', 'bottle'):
        o = objs[(objs.category_name == cls) & (objs.iscrowd == 0)].copy()
        o['touch'] = (o.bbox_x < 2) | (o.bbox_y < 2) | (o.bbox_x + o.bbox_width > o.image_width - 2) | \
                     (o.bbox_y + o.bbox_height > o.image_height - 2)
        big = o.groupby('image_id').annotation_area.apply(lambda s: s.sort_values(ascending=False).tolist())
        ok_img = {i for i, a in big.items() if len(a) == 1 or a[0] >= 2 * a[1]}
        o = o[(o.sharp_detected == 1) & (o.bbox_width >= 64) & (o.bbox_height >= 64) & ~o.touch &
              o.image_id.isin(ok_img)]
        o = o[o.annotation_area == o.groupby('image_id').annotation_area.transform('max')]
        if cls in ('person', 'bottle'):
            o = o[o.aspect_ratio < 0.8]
            sel = o.sort_values('annotation_area', ascending=False).head(MAX_PER_CLASS)
            sel = sel.assign(prompt_key=cls)
        else:
            side = o[o.aspect_ratio > 1.25].sort_values('annotation_area', ascending=False)
            front = o[o.aspect_ratio <= 1.25].sort_values('annotation_area', ascending=False)
            k = min(len(front), MAX_PER_CLASS // 2)
            sel = pd.concat([front.head(k).assign(prompt_key='bus_front'),
                             side.head(MAX_PER_CLASS - k).assign(prompt_key='bus_side')])
        sel = sel.assign(n_eligible=len(o))
        rows.append(sel)
    cand = pd.concat(rows, ignore_index=True)
    cand['edit_target'] = cand.prompt_key.map(lambda k: PROMPTS[k]['target'])
    cand['class'] = cand.category_name
    cand['file'] = cand.image_id.map(lambda i: f'{i:012d}.png')
    cols = ['class', 'image_id', 'file', 'annotation_id', 'bbox_x', 'bbox_y', 'bbox_width', 'bbox_height',
            'aspect_ratio', 'annotation_area', 'object_size_group', 'sharp_conf', 'edit_target', 'prompt_key',
            'n_eligible']
    os.makedirs(os.path.join(AI, 'annotations'), exist_ok=True)
    cand[cols].to_csv(os.path.join(AI, 'candidates.csv'), index=False)

    import cv2
    for r in cand.itertuples():
        d = os.path.join(AI, 'source', r.category_name)
        os.makedirs(d, exist_ok=True)
        os.makedirs(os.path.join(AI, 'edited', r.category_name), exist_ok=True)
        src = os.path.join(DATA, 'sharp', r.file)
        shutil.copy(src, os.path.join(d, r.file))
        im = cv2.imread(src)
        x, y, w, h = map(int, (r.bbox_x, r.bbox_y, r.bbox_width, r.bbox_height))
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 0), 5)
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.imwrite(os.path.join(d, r.file.replace('.png', '_box.png')), im)
    for cls in ('person', 'bus', 'bottle'):
        open(os.path.join(AI, 'edited', cls, '.keep'), 'w').close()

    ids = sorted(set(cand.image_id))
    sub = dict(info=dict(description='RQ3 AI-edit candidates: original COCO val2017 annotations of the source images'),
               images=coco.loadImgs(ids), annotations=coco.loadAnns(coco.getAnnIds(imgIds=ids)),
               categories=coco.loadCats(coco.getCatIds()))
    json.dump(sub, open(os.path.join(AI, 'annotations', 'source_annotations.json'), 'w'))
    template = dict(
        info=dict(description='RQ3 AI-edited images: GT boxes drawn by a person on the EDITED image. COCO format; '
                              'extra fields in images[] record how the image was made.'),
        images=[dict(id=900000001, file_name='edited/person/000000012345_lying1.png', width=640, height=480,
                     source_image_id=12345, source_annotation_id=0, edit_target='lying', generator='<tool + model>',
                     generator_version='<version/date>', prompt='<exact prompt>', seed='<seed or n/a>',
                     annotator='<name>', note='EXAMPLE ENTRY - replace or delete')],
        annotations=[dict(id=1, image_id=900000001, category_id=cats['person'], bbox=[100.0, 200.0, 300.0, 120.0],
                          area=36000.0, iscrowd=0, edited_object=True, note='EXAMPLE ENTRY - replace or delete')],
        categories=coco.loadCats(coco.getCatIds()))
    json.dump(template, open(os.path.join(AI, 'annotations', 'ai_annotations_template.json'), 'w'), indent=1,
              ensure_ascii=False)
    pr = [dict(image_id=r.image_id, file=r.file, annotation_id=r.annotation_id, cls=r.category_name,
               current_box_wh=f'{r.bbox_width:.0f}x{r.bbox_height:.0f}', edit_target=r.edit_target,
               prompt_en=PROMPTS[r.prompt_key]['en'], prompt_ko=PROMPTS[r.prompt_key]['ko']) for r in cand.itertuples()]
    pd.DataFrame(pr).to_csv(os.path.join(AI, 'prompts.csv'), index=False)
    with open(os.path.join(AI, 'prompts.md'), 'w') as f:
        f.write('# 편집 프롬프트 (후보별)\n\n편집할 객체는 `source/<class>/<id>_box.png`의 노란 박스입니다. '
                '이미지 편집 도구에 원본 PNG와 아래 프롬프트를 넣고, 필요하면 노란 박스 영역을 마스크로 지정하세요.\n\n')
        for k, p in PROMPTS.items():
            ids_k = cand[cand.prompt_key == k].file.tolist()
            f.write(f'## {k} → {p["target"]} ({len(ids_k)}장)\n\n대상: {", ".join(ids_k) if ids_k else "없음"}\n\n'
                    f'- EN: {p["en"]}\n- KO: {p["ko"]}\n\n')
    open(os.path.join(AI, 'README.md'), 'w').write(README)
    print(cand.groupby(['class', 'prompt_key']).size().to_string())
    print('eligible per class:', cand.groupby('class').n_eligible.first().to_dict())


if __name__ == '__main__':
    main()
