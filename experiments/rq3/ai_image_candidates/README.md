# RQ3 AI 편집 이미지 후보 (준비 단계: 아직 AI 이미지 없음)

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
