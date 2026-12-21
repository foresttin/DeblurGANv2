"""Write experiments/realdata/REALDATA_RESULTS.md from the CSVs of scripts/realdata_eval.py.

Every number in the document is read from experiments/realdata/*.csv here; every sentence that depends on a result
is guarded by an assertion (claim), so the text fails loudly instead of going stale if the CSVs change.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'experiments', 'realdata')
BB = {'mob': 'MobileNet', 'inc': 'Inception'}
COND = {'none': '복원 없음', 'standard': '그대로 복원', 'rot90': '회전 복원', 'tta': 'TTA'}


def claim(ok, msg):
    if not ok:
        raise AssertionError('text claim no longer true: ' + msg)


def table(header, rows):
    import re
    num = re.compile(r'^\**[-+–]?(\d|–)')  # right-align a column only if every cell looks numeric
    al = ['---'] + ['--:' if all(num.match(str(r[j])) for r in rows) else '---' for j in range(1, len(header))]
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(al) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def f2(v):
    return '–' if pd.isna(v) or v == 0 else f'{v:.2f}'


def main():
    p = pd.read_csv(os.path.join(OUT, 'per_image.csv'))
    sb = pd.read_csv(os.path.join(OUT, 'summary_blur.csv'))
    ss = pd.read_csv(os.path.join(OUT, 'summary_sharp.csv'))
    inp = pd.read_csv(os.path.join(OUT, 'inputs.csv'))
    info = json.load(open(os.path.join(OUT, 'run_info.json')))
    main4, aux3 = info['main4'], info['aux3']
    blur = p[p.set == 'blur']
    tc = lambda size, bb, ph, c: float(blur.query('size==@size and backbone==@bb and photo==@ph and condition==@c')
                                       .train_max_conf.iloc[0])
    sbr = lambda size, bb, st: sb.query('size==@size and backbone==@bb and set==@st').iloc[0]

    # ---- claims behind the interpretation
    claim(set(inp[inp.set == 'blur'].exif_orientation) == {1}, 'all blurred photos stored upright (EXIF 1)')
    r = sbr(640, 'mob', 'main4')
    claim(r.standard_gt_rot90 == 0 and r.standard_lt_rot90 == 4, 'mob 640 main4: rot90 higher in 4/4')
    claim(abs(r.mean_diff_standard_minus_rot90) < 0.05, 'mob 640 main4: small difference')
    r = sbr(640, 'inc', 'main4')
    claim(r.standard_gt_rot90 == 1 and r.standard_lt_rot90 == 3, 'inc 640 main4: 1 vs 3')
    claim(sbr(1280, 'mob', 'main4').standard_gt_rot90 == sbr(1280, 'mob', 'main4').standard_lt_rot90 == 2,
          'mob 1280 main4: 2 vs 2')
    claim(all(sbr(s, b, 'main4').standard_gt_rot90 < 3 for s in (640, 1280) for b in BB),
          'no size/backbone where standard wins in >= 3 of 4 main photos')
    none_det = blur.query('size==640 and backbone=="mob" and condition=="none"')
    claim(int(none_det.train_detected.sum()) == 6, 'train detected without restoration in 6 of 7 photos')
    claim(all(sbr(640, b, 'main4').mean_train_conf_standard < sbr(640, b, 'main4').mean_train_conf_none for b in BB),
          '640 main4: standard restoration lowers mean train conf vs none')
    d52 = blur.query('photo=="DSC04052" and condition=="standard" and backbone=="inc"')
    claim(all(d52.train_detected == 1) and
          blur.query('photo=="DSC04052" and condition=="none"').train_detected.sum() == 0, 'DSC04052 case')
    claim(ss.lost.max() <= 2 and ss.new.max() <= 3 and ss.mean_conf_change_matched.abs().max() < 0.01 and
          ss.mean_psnr_vs_input.min() > 40, 'sharp control: small change')
    pers = blur.query('size==640 and photo in @main4')
    claim(pers.groupby('photo').person_max_conf.agg(lambda x: x.max() - x.min()).max() < 0.03,
          'person conf in main photos nearly unchanged')

    w = []
    w.append('# 실제 사진 검증 실험 결과\n')
    w.append(f'`scripts/realdata_eval.py`(실행 {info["date"]}, {info["seconds"]:.0f}초)의 결과 CSV에서 '
             '`scripts/make_realdata_md.py`가 숫자를 읽어 만든 문서다. 학습은 하지 않았고 추론만 했다.\n')
    w.append('## 1. 무엇을 확인하려 했나\n')
    w.append('합성 블러 실험(RQ3·RQ4)에서는 DeblurGAN-v2가 **수평 블러를 수직 블러보다 잘 복원**했다. 입력을 90° 돌려 '
             '복원하면(회전 복원) 이 관계가 뒤집혔다. 그렇다면 기차가 수평으로 지나가며 생긴 **실제 모션 블러**에서도 '
             '"그대로 복원"(생성기 입장에서 수평 블러)이 "회전 복원"(생성기 입장에서 수직 블러)보다 탐지에 유리해야 한다. '
             '이것을 기차(train) confidence로 확인했다.\n')
    w.append('## 2. 데이터와 방법\n')
    w.append(f'- 블러 사진 7장: 기차가 수평으로 지나가는 장면(용산 백빈건널목, Sony ILCE-7M5, 1/13~1/30초). 주 분석 4장 '
             f'({", ".join(main4)})은 **결과를 보기 전에** "블러 방향이 가장 분명한 4장"으로 정했다. 나머지 3장'
             f'({", ".join(aux3)})은 보조다.\n'
             '- 선명 대조군 7장: 블러가 없는 사진. 복원이 멀쩡한 사진을 망가뜨리는지 본다.\n'
             '- 사진 방향: 7장 모두 EXIF 회전값이 1(이미 똑바로 저장됨)이었다. 줄인 입력을 직접 열어 기차 블러가 수평인 것을 '
             '확인했다.\n'
             '- 전처리: 긴 변을 640 px(주)와 1280 px(보조)로 줄였다(`cv2.INTER_AREA`).\n'
             '- 조건(백본마다): ① 복원 없음, ② 그대로 복원, ③ 90° 회전 → 복원 → −90°, ④ TTA(②와 ③의 픽셀 평균). '
             '복원 코드는 RQ4와 같다(`Deblurrer.pipeline`).\n'
             '- 탐지: YOLO11n(기존 실험과 같은 가중치), 항상 원래 방향 이미지에 적용, conf 0.25, NMS IoU 0.7, imgsz 640.\n'
             '- 판단 기준(실험 전에 정함): 주 분석 4장과 전체 7장에서 "기차 confidence가 ② > ③인 사진 수"와 평균 '
             'confidence. 사진마다 정답 상자(GT)가 없으므로 recall이 아니라 confidence를 본다.\n')

    w.append('## 3. 사진별 기차 confidence\n')
    w.append('값은 그 사진에서 가장 높은 train 탐지의 confidence다. "–"는 train이 탐지되지 않음(conf 0.25 미만)이다. '
             '굵은 글씨는 ②와 ③ 중 높은 쪽이다.\n')
    for size in (640, 1280):
        rows = []
        for grp, phs in (('주', main4), ('보조', aux3)):
            for ph in phs:
                row = [f'{grp} {ph}']
                for bb in BB:
                    v = {c: tc(size, bb, ph, c) for c in COND}
                    s_, r_ = v['standard'], v['rot90']
                    for c in COND:
                        t = f2(v[c])
                        if c in ('standard', 'rot90') and s_ != r_ and v[c] == max(s_, r_):
                            t = f'**{t}**'
                        row.append(t)
                rows.append(row)
        hdr = ['사진'] + [f'{BB[bb][:3]} {COND[c]}' for bb in BB for c in COND]
        w.append(f'**긴 변 {size} px{" (주)" if size == 640 else " (보조)"}**\n')
        w.append(table(hdr, rows) + '\n')

    w.append('## 4. 요약: "그대로 복원 > 회전 복원"인 사진 수\n')
    w.append('합성 실험대로라면 "② > ③"이 많아야 한다. 부호 검정 p는 참고용이다(사진 수가 매우 적고, 8개 칸을 보정하지 '
             '않았다).\n')
    rows = []
    for size in (640, 1280):
        for bb in BB:
            for st, lab in (('main4', '주 4장'), ('all7', '전체 7장')):
                r = sbr(size, bb, st)
                rows.append([f'{size} px', BB[bb], lab, f'{int(r.standard_gt_rot90)} / {int(r.standard_lt_rot90)} / '
                                                       f'{int(r.tie)}',
                             f'{r.mean_diff_standard_minus_rot90:+.3f}', f'{r.sign_test_p_two_sided:.3f}',
                             f'{r.mean_train_conf_none:.3f}', f'{r.mean_train_conf_standard:.3f}',
                             f'{r.mean_train_conf_rot90:.3f}', f'{r.mean_train_conf_tta:.3f}'])
    w.append(table(['크기', '백본', '사진', '② > ③ / ② < ③ / 같음', '평균 차이 ② − ③', '부호 검정 p',
                    '평균 conf ①', '②', '③', '④'], rows) + '\n')
    w.append('평균 conf는 train이 탐지되지 않은 사진을 0으로 넣은 평균이다.\n')

    w.append('## 5. 선명 대조군: 복원 전후 탐지 변화\n')
    w.append('복원 전 탐지와 복원 후 탐지를 같은 클래스·IoU ≥ 0.5로 짝지었다. "유지"는 둘 다 있음, "사라짐"은 복원 후 '
             '없어짐, "새로 생김"은 복원 후에만 있음이다.\n')
    rows = []
    for r in ss.itertuples():
        rows.append([f'{r.size} px', BB[r.backbone], COND[r.condition], r.n_det_input, r.n_det_restored, r.kept, r.lost,
                     r.new, f'{r.mean_conf_change_matched:+.3f}', f'{r.mean_psnr_vs_input:.1f}'])
    w.append(table(['크기', '백본', '조건', '탐지 수 (전)', '탐지 수 (후)', '유지', '사라짐', '새로 생김',
                    '짝지은 탐지의 conf 평균 변화', '입력 대비 PSNR (dB)'], rows) + '\n')

    r6m, r6i = sbr(640, 'mob', 'main4'), sbr(640, 'inc', 'main4')
    r12m = sbr(1280, 'mob', 'main4')
    w.append('## 6. 해석\n')
    w.append(f'- **합성 실험의 방향 효과는 실제 사진에서 나타나지 않았다.** 주 분석(640 px)에서 "그대로 복원"이 "회전 복원"'
             f'보다 기차 confidence가 높았던 사진은 MobileNet {int(r6m.standard_gt_rot90)}/4장, Inception '
             f'{int(r6i.standard_gt_rot90)}/4장이었다. 크기와 백본을 바꾼 어느 칸에서도 4장 중 3장 이상에서 "그대로 복원"이 '
             '높은 경우는 없었다.\n'
             f'- MobileNet 640 px에서는 오히려 4장 모두 회전 복원 쪽이 높았다. 하지만 차이가 작고(평균 '
             f'{r6m.mean_diff_standard_minus_rot90:+.3f}), 1280 px에서는 {int(r12m.standard_gt_rot90)} 대 '
             f'{int(r12m.standard_lt_rot90)}로 갈렸다. 전체 7장으로 넓히면 MobileNet 640 px의 부호 검정 p가 '
             f'{sbr(640, "mob", "all7").sign_test_p_two_sided:.3f}(같음 1장 제외 6장 모두 회전 복원이 높음)이지만, 8개 칸을 '
             '보정하지 않은 참고값이고 1280 px에서는 다시 나오지 않았다. 주 분석 사진은 4장뿐이다. 그래서 "실제 사진에서는 반대 방향이다"라고 말할 '
             '근거도 없다. 이 자료로는 **방향 효과를 확인할 수 없었다**고 쓰는 것이 정확하다.\n'
             f'- **복원 자체가 기차 탐지를 거의 바꾸지 못했다.** 복원 없이도 7장 중 {int(none_det.train_detected.sum())}장에서 '
             f'기차가 탐지됐다. 640 px 주 분석에서 "그대로 복원"의 평균 confidence는 복원 없음보다 오히려 조금 낮았다'
             f'(MobileNet {r6m.mean_train_conf_none:.3f} → {r6m.mean_train_conf_standard:.3f}, Inception '
             f'{r6i.mean_train_conf_none:.3f} → {r6i.mean_train_conf_standard:.3f}). 그림을 보면 복원 뒤에도 기차는 여전히 '
             '길게 번져 있다.\n'
             '- 합성 실험과 다른 점이 많다. 합성 블러는 **이미지 전체**에 11~31 px의 직선 블러를 넣었다. 실제 사진은 '
             '**움직이는 기차만** 번지고 사람과 배경은 선명하다. 기차의 번짐 길이도 640 px 기준으로 합성 실험보다 훨씬 길어 '
             '보인다(측정하지는 않았다). 복원 모델이 다루기 어려운 블러라서 방향 차이가 드러날 여지가 작았을 수 있다. 이것은 '
             '가능한 설명일 뿐 확인한 것은 아니다.\n'
             '- 보조 사진 DSC04052는 복원 없이 기차가 탐지되지 않았다. Inception "그대로 복원"에서만 탐지됐다(640 px '
             f'{tc(640, "inc", "DSC04052", "standard"):.2f}, 1280 px {tc(1280, "inc", "DSC04052", "standard"):.2f}). 한 장의 '
             '사례라 일반화할 수 없다.\n'
             '- 사람(person) confidence는 주 분석 4장에서 조건에 따라 거의 변하지 않았다(차이 0.03 미만). 선명한 부분은 '
             '복원해도 그대로라는 뜻이다.\n'
             '- **선명 대조군에서는 복원이 탐지를 거의 바꾸지 않았다.** 27개 탐지 중 사라진 것은 조건마다 1~2개, 짝지은 탐지의 '
             'confidence 변화는 평균 ±0.01 미만, 입력 대비 PSNR은 40 dB 이상이었다. RQ4 15절(선명 원본에 복원을 걸어도 탐지는 '
             '거의 그대로)과 같은 방향이다.\n')
    w.append('## 7. 한계\n')
    w.append('- 사진 수가 매우 적다(주 4장, 전체 7장). 통계적 결론을 낼 수 없고, 사례 관찰로만 쓴다.\n'
             '- 정답 상자(GT)가 없어서 recall·mAP가 아니라 confidence를 비교했다. confidence는 탐지 성공 여부와 같지 않다.\n'
             '- 블러 사진 7장은 모두 같은 장소에서 같은 카메라로 같은 촬영에서 찍은 사진이다. 블러 길이도 재지 않았다.\n'
             '- 블러가 기차에만 있는 물체 블러라서, 이미지 전체가 번지는 합성 블러(카메라 흔들림과 비슷)와 조건이 다르다.\n'
             '- 이 실험은 독립된 검증 데이터라기보다 "실제 사진에서도 같은 경향이 보이는지" 보는 예시다.\n')
    w.append('## 8. 그림\n')
    pub = json.load(open(os.path.join(OUT, 'public_figures_check.json')))
    det_ok, det_n = map(int, pub['detections_equal'].split('/'))
    fig_ok, fig_n = map(int, pub['figures_pixel_identical'].split('/'))
    claim(det_ok == det_n and fig_ok == fig_n and not pub['flags'], 'public copies reproduce the experiment')
    w.append('결과를 고르지 않고 14장 × 백본 2 × 크기 2를 모두 저장했다. 대표 예시는 직접 고르면 된다.\n'
             '- 원본 그림은 `figures/<크기>/<백본>/`에 있다. 사진, `inputs/`, `figures/`에는 사람을 알아볼 수 있는 얼굴이 '
             '있어서 공개 저장소에 올리지 않는다.\n'
             f'- **공개용 사본은 `figures_public/<크기>/<백본>/`에 있다(파일 이름 같음).** 모든 사람의 얼굴·머리와 읽을 수 '
             f'있는 번호판을 모자이크했다. 모자이크는 탐지가 끝난 뒤에 넣었으므로 상자와 confidence는 원본 이미지의 값 '
             f'그대로다. 만들 때 복원과 탐지를 다시 계산해 탐지 {det_ok}/{det_n}세트가 `detections.csv`와 같고, 모자이크 '
             f'없이 합성한 그림 {fig_ok}/{fig_n}장이 `figures/`와 픽셀 단위로 같음을 확인했다. 가린 영역은 얼굴 검출기'
             f'(YuNet) 결과 {pub["yunet_detections"]}개 중 눈으로 확인한 사람 얼굴 {pub["yunet_kept"]}개와 직접 표시한 '
             f'{pub["manual_regions"]}곳(작은 행인, 뒤돌아선 사람, 번호판)이다(`face_regions.json`).\n'
             '- 실내 인물 사진 `iPhone_IMG_8082`의 그림은 모자이크한 사본도 공개 저장소에 올리지 않는다. 수치는 그대로 표와 '
             'CSV에 포함돼 있다.\n'
             '- `<set>__<사진>_row.png`: [입력 | 그대로 복원 | 회전 복원 | TTA]에 탐지 상자(파랑 = train, 주황 = person, '
             '회색 = 기타)와 confidence를 그린 것\n'
             '- `<set>__<사진>_crop.png`: 같은 그림의 기차 영역 확대. 확대 영역은 그 사진의 모든 조건·백본에서 나온 train 상자를 '
             '합치고 여백 15%를 더한 것이다(`crop_regions.csv`). 결과를 보고 고르지 않았다. 확대는 최근접 보간이라 선명화 효과가 '
             '없다.\n'
             '- 그림은 실제 추론 출력이고, 선명화나 편집을 하지 않았다(공개용 사본의 모자이크만 예외).\n')
    w.append('## 9. 파일\n')
    w.append(table(['파일', '내용'], [
        ['`per_image.csv`', '사진 × 크기 × 백본 × 조건별 train·person 탐지 여부와 confidence, 전체 탐지 수'],
        ['`summary_blur.csv`', '4절 요약표'],
        ['`summary_sharp.csv`, `sharp_matching.csv`', '5절 선명 대조군 요약과 탐지 짝짓기 상세'],
        ['`detections.csv`', '모든 탐지(클래스, confidence, 상자)'],
        ['`inputs.csv`, `inputs/`', 'EXIF 회전값, 원본·축소 크기, 축소한 입력(PNG)'],
        ['`crop_regions.csv`', '확대 그림의 영역'],
        ['`run_info.json`', '실행 설정'],
        ['`figures/`, `figures_public/`', '비교 그림 원본(로컬 전용)과 얼굴·번호판을 모자이크한 공개용 사본'],
        ['`face_regions.json`, `public_figures_check.json`', '모자이크 영역(좌표, 채택·제외 사유)과 재현 검증 결과'],
    ]) + '\n')
    open(os.path.join(OUT, 'REALDATA_RESULTS.md'), 'w').write('\n'.join(w))
    print('wrote', os.path.join(OUT, 'REALDATA_RESULTS.md'))


if __name__ == '__main__':
    main()
