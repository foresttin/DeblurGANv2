"""Build experiments/rq3/RQ3_RESULTS.md (Korean). Every result number is read from the RQ3 CSV/JSON files through
rq3_numcheck.Numbers, which records its source; scripts/rq3_numcheck.py re-derives all of them afterwards and also
rejects any decimal number in the document that has no recorded source.
Which comparisons are written and the interpretation sentences were chosen by a person (and the AI assistant);
the numbers and the hypothesis verdicts (CI-based, see rq3_stats.py) are filled in from the data.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import AR_GROUPS, LENGTHS, OUT  # noqa: E402
from rq3_numcheck import Numbers  # noqa: E402

N = Numbers()
GAP, CON, REC = 'metrics/directional_gap.csv', 'statistics/contrasts.csv', 'metrics/group_recall.csv'
RED, RR, TR = 'metrics/gap_reduction.csv', 'metrics/recovery_rate.csv', 'metrics/transition_probs.csv'
CM, GLM, PRIM = 'metrics/condition_metrics.csv', 'statistics/glm_direction_x_ar.csv', 'statistics/primary_tests.csv'
MOD, MDIFF = 'statistics/rbl_models.csv', 'statistics/rbl_model_differences.csv'
FLIP, BAL = 'statistics/flip_within_class.csv', 'statistics/flip_matching_balance.csv'
GR_NAME = {'extreme_vertical': '극세로형 EV (AR≤0.5)', 'vertical': '세로형 V (0.5<AR<0.8)',
           'square': '정사각형에 가까움 S (0.8≤AR≤1.25)', 'horizontal': '가로형 H (1.25<AR<2)',
           'extreme_horizontal': '극가로형 EH (AR≥2)', 'all': '전체'}
M_NAME = {'none': '블러(복원 없음)', 'v2_mobilenet': 'MobileNet 복원', 'v2_inception': 'Inception 복원'}
RR_FLAG = {'nan': '', 'denominator_ci_includes_0': '분모의 CI가 0 포함', 'denominator<=0': '분모 ≤ 0'}
MODEL_SHORT = {'A_abs_length': '절대 L', 'S_area_only': '면적만', 'A2_abs_length_plus_area': 'L + 면적',
               'B_iso_rel_length_no_direction': '방향 없는 상대 길이', 'B_rbl': 'RBL', 'B2_rbl_plus_area': 'RBL + 면적',
               'B3_rbl_plus_iso': 'RBL + 방향 없는 상대 길이', 'C_noint_full_without_direction_x_AR': 'C(방향×AR 없음)',
               'C_full': 'C', 'C_full_plus_rbl': 'C + RBL', 'no clear difference': '차이 불분명(CI가 0 포함)'}
VERD = {'consistent': '**가설과 일치**', 'opposite': '**가설과 반대**', 'inconclusive': '판단 보류(CI가 0 포함)'}


def q(**k):
    return ' and '.join(f'{a}=={b!r}' if isinstance(b, str) else f'{a}=={b}' for a, b in k.items())


def g(f, col, fmt='{:.1f}', scale=100, **k):
    return N.get(f, q(**k), col, fmt, scale)


def n(f, col, **k):
    return N.get(f, q(**k), col, '{:.0f}', 1)


def est_ci(f, est, lo, hi, fmt='{:+.1f}', scale=100, **k):
    return f'{g(f, est, fmt, scale, **k)} [{g(f, lo, fmt, scale, **k)}, {g(f, hi, fmt, scale, **k)}]'


def verdict(f, **k):
    return N.get(f, q(**k), 'verdict', mapping=VERD)


def gap_cell(pop, grp, m, L, grouping='ar_group'):
    kk = dict(population=pop, grouping=grouping, group=grp, method=m, blur_length=L)
    return est_ci(GAP, 'dR', 'dR_ci_lo', 'dR_ci_hi', **kk)


def con(test, pop, m, L, size='all'):
    kk = dict(test=test, population=pop, method=m, blur_length=L, size_stratum=size)
    return est_ci(CON, 'estimate', 'ci_lo', 'ci_hi', **kk), verdict(CON, **kk)


def table(header, rows):
    out = ['| ' + ' | '.join(h.replace('|', '\\|') for h in header) + ' |', '|' + '|'.join(['---'] + ['--:'] * (len(header) - 1)) + '|']
    out += ['| ' + ' | '.join(str(c).replace('|', '\\|') for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    rq3 = OUT
    res = pd.read_csv(os.path.join(rq3, 'predictions', 'results.csv'))
    n_runs = int((res.n_images == 1000).sum())
    have_models = os.path.exists(os.path.join(rq3, MOD))
    ai_done = os.path.exists(os.path.join(rq3, 'ai_image_candidates', 'annotations', 'ai_annotations.json'))
    pipe = json.load(open(os.path.join(rq3, 'ai_images', 'pipeline_test', 'pipeline_check.json'))) if os.path.exists(
        os.path.join(rq3, 'ai_images', 'pipeline_test', 'pipeline_check.json')) else None
    L0 = 21
    S = []
    w = S.append
    for c in (0.5, 0.8, 1.25, 0.25, 0.001, 0.01, 0.7, 0.1):  # design constants used in the text (not results)
        N.const(c)

    # ------------------------------------------------------------------ header
    w('# RQ3 결과: 객체 종횡비와 모션 블러 방향\n')
    w('이 문서는 `scripts/make_rq3_results_md.py`가 `experiments/rq3/` 아래 CSV에서 숫자를 읽어 만든다. 문서 속 수치는 '
      '모두 출처(파일, 행 조건, 열)가 `RQ3_numbers.json`에 기록되고, `scripts/rq3_numcheck.py`가 원본 CSV에서 다시 계산해 '
      '일치하는지 검사한다. 출처가 기록되지 않은 소수가 문서에 있어도 검사에서 실패한다. 해석 문장은 사람이(AI 도움을 받아) 썼다.\n')
    w('**진행 상태**\n')
    w(table(['항목', '상태'], [
        ['EDA, 커널 생성·검증, smoke test', '완료'],
        [f'COCO 1000장 추론: 4방향 × 3길이 × 3방법 = 36개 run', f'완료 ({n_runs}/36)'],
        ['객체 단위 분석, 부트스트랩 CI, GLM, RBL 모형, 클래스 내 형태 반전', '완료'],
        ['그래프 Fig 1~7, 보조 그림, 정성 비교 이미지', '완료'],
        ['AI 편집 이미지 후보·프롬프트·주석 도구·실행 스크립트', '준비 완료 (파이프라인 시험 통과)' if pipe and pipe[
            'all_equal'] else '준비 완료'],
        ['AI 편집 이미지 실험', '완료' if ai_done else '**미완료: AI 이미지가 아직 없음** (결과를 만들거나 추정하지 않았다)'],
    ]) + '\n')

    # ------------------------------------------------------------------ 1
    w('## 1. 연구 동기\n')
    w('- 질문 1에서 평균 PSNR을 같게 맞춰도 선형 블러와 궤적 블러의 탐지 성능이 달랐다. 이미지 전체 화질 지표만으로는 '
      '탐지가 얼마나 망가지는지 설명할 수 없다는 뜻이다.\n'
      '- 질문 1의 선형 블러는 이미지마다 각도를 0~180° 사이에서 무작위로 뽑았다(`scripts/degradations.py`). 그래서 블러 '
      '**방향**의 효과는 평균 속에 섞여 보이지 않았다.\n'
      '- 블러는 한 방향으로만 윤곽을 번지게 한다. 같은 21 px라도 폭이 좁은 축으로 번지면 물체 크기에 비해 많이 번지고, '
      '긴 축으로 번지면 상대적으로 덜 번진다. 그러면 세로로 긴 사람은 수평 블러에, 가로로 긴 버스는 수직 블러에 더 '
      '약할 수 있다. 이것을 물체의 종횡비(AR)와 블러 방향의 관계로 확인한다.\n'
      '- 실제 촬영에서 흔들림은 방향을 가진다(수평 패닝, 차량 진행 방향). 어느 방향의 블러가 어떤 물체에 위험한지, '
      '디블러링 모델이 그 차이를 줄이는지 알면 카메라 배치나 모델 선택에 쓸 수 있다.\n')

    # ------------------------------------------------------------------ 2
    w('## 2. 기존 실험과의 연결점\n')
    shq = "model_tag=='none' and condition=='sharp'"
    w(table(['항목', '질문 1·2', '질문 3 (이번)'], [
        ['평가 이미지', 'COCO val2017 1000장(시드 고정)', '같은 1000장, 같은 GT'],
        ['탐지기', 'YOLO11n, imgsz 640, conf 0.001', '같은 설정(값은 `config.json`)'],
        ['디블러링', 'DeblurGAN-v2 MobileNet / Inception 공개 가중치', '같은 가중치, 같은 추론 방식(원본 predict.py의 train-mode BN)'],
        ['선명 원본 기준', f'mAP50-95 {N.get(CM, shq, "map50_95", "{:.4f}", 1)}, Recall {N.get(CM, shq, "recall_c025", "{:.4f}", 1)}',
         '질문 1의 선명 원본 탐지 결과를 그대로 재사용(설정이 같음)'],
        ['블러 세기', '평균 PSNR 목표(28~20 dB)에 맞춰 길이 보정', '**물리적 길이 고정**(11/21/31 px), PSNR은 결과로 측정'],
        ['블러 방향', '이미지마다 무작위', '**0°/45°/90°/135° 고정**(조건당 모든 이미지에 같은 커널)'],
        ['평가 단위', '이미지 전체(mAP, P/R)', '이미지 전체 + **객체 단위 추적**(annotation_id)'],
        ['불확실성', '신뢰구간 없음', '**이미지 단위 클러스터 부트스트랩 95% CI**(B=2000)'],
    ]) + '\n')
    w('질문 1·2의 코드와 결과(`experiments/eval/`, `RESULTS.md`)는 건드리지 않았다. 질문 3의 결과는 모두 `experiments/rq3/`에 있다.\n')

    # ------------------------------------------------------------------ 3, 4
    w('## 3. 연구 질문\n')
    w('**RQ3.** 객체의 종횡비(Aspect Ratio)와 모션 블러 방향의 상대적 관계가 객체 탐지 및 디블러링 성능에 미치는 영향은 무엇인가?\n')
    w('- RQ3-1. 객체의 가로세로 형태에 따라 취약한 모션 블러 방향이 달라지는가?\n'
      '- RQ3-2. 객체의 종횡비가 극단적일수록 블러 방향에 따른 탐지 성능의 차이가 증가하는가?\n'
      '- RQ3-3. DeblurGAN-v2를 적용하면 객체 형태에 따른 방향별 탐지 성능 격차가 완화되는가?\n'
      '- RQ3-4. 동일한 클래스 내에서도 객체의 형태가 반전되면 취약한 블러 방향이 반전되는가?\n'
      '- RQ3-5. 절대적인 블러 길이보다 객체 크기를 고려한 상대적 블러 길이가 객체 탐지 실패를 더 잘 설명할 수 있는가?\n')
    w('## 4. 연구 가설\n')
    w('가설은 검증 대상이다. 결과에 맞춰 조건이나 데이터를 바꾸지 않았고, 반대 결과도 그대로 적는다.\n')
    w(table(['가설', '내용', '이 실험에서 무엇을 보면 되는가', '가설이 맞다면'], [
        ['H1', '짧은 축과 평행한 블러가 더 해롭다', 'ΔR = R(0°) − R(90°)를 세로형(EV+V)과 가로형(H+EH)에서 비교. '
         '상호작용 I = ΔR(가로형) − ΔR(세로형)', '세로형 ΔR < 0, 가로형 ΔR > 0, I > 0'],
        ['H2', 'AR이 1에서 멀수록 방향 차이가 크다', 'ΔR(EV) − ΔR(V), ΔR(EH) − ΔR(H), GLM의 v90 × log2AR 계수',
         '각각 < 0, > 0, 계수 < 0'],
        ['H3', 'DeblurGAN-v2가 형태별 방향 격차를 줄인다', '|I|(블러) − |I|(복원), G(블러) − G(복원). 절대 Recall과 함께 해석',
         '> 0'],
        ['H4', '같은 클래스에서 형태가 바뀌면 취약 방향도 바뀐다', '같은 클래스의 세로형·가로형 박스를 면적으로 1:1 매칭, '
         'flip = ΔR(가로형) − ΔR(세로형)', '세로형 ΔR < 0 < 가로형 ΔR, flip > 0'],
        ['H5', '크기로 정규화한 상대 블러 길이(RBL)가 절대 길이보다 실패를 더 잘 설명한다', 'GroupKFold 로지스틱 모형의 '
         'out-of-fold log loss·AUC. 방향 정보의 기여는 RBL과 "방향 없는 상대 길이" L/√(WH)의 비교로 따로 본다',
         'RBL 모형이 더 좋음(log loss 차이 < 0)'],
    ]) + '\n')
    w('**사전에 정한 주 검정(primary tests).** 36개 run이 끝나기 전, 21 px 90° 결과를 보기 전에 `scripts/rq3_stats.py`에 '
      '아래 4개를 주 검정으로 고정했다. 이 묶음에만 Holm 보정을 적용한다. 나머지 비교(다른 길이, 크기 층, 클래스, 신뢰도 등)는 '
      '탐색적 분석이다.\n')
    w('- P1 (H1): 블러, 21 px, 전체 GT의 I > 0\n- P2 (H1/H2): 블러, 21 px, 전체 GT, 크기·클래스 통제 GLM의 v90 × log2AR 계수 < 0\n'
      '- P3 (H3): 21 px, 전체 GT의 |I|(블러) − |I|(복원) > 0 (MobileNet, Inception 각각)\n'
      '- P4 (H5): 선명 탐지 객체, 블러 12조건에서 log loss(RBL) − log loss(L/√(WH)) < 0\n')

    # ------------------------------------------------------------------ 5
    E = 'eda/ar_group_summary.csv'
    w('## 5. 데이터셋 구성 및 EDA\n')
    w(f'- 주석 {N.getj("eda/summary.json", "n_annotations", "{:.0f}", 1)}개 중 crowd {N.getj("eda/summary.json", "n_crowd", "{:.0f}", 1)}개를 '
      f'제외한 **유효 객체 {N.getj("eda/summary.json", "n_valid", "{:.0f}", 1)}개**, 이미지 '
      f'{N.getj("eda/summary.json", "n_images", "{:.0f}", 1)}장, 클래스 {N.getj("eda/summary.json", "n_classes", "{:.0f}", 1)}개. '
      f'크기가 0인 박스는 없다. 한 변이 2 px 미만인 박스 {N.getj("eda/summary.json", "n_bbox_side_below_2px", "{:.0f}", 1)}개는 '
      '지우지 않고 그대로 두었다.\n'
      f'- 선명 원본에서 탐지된 객체 {N.getj("eda/summary.json", "sharp_detected", "{:.0f}", 1)}개(객체 단위 recall '
      f'{N.getj("eda/summary.json", "sharp_recall", "{:.4f}", 1)}). 질문 1의 이미지 단위 recall과 같다(같은 매칭 규칙이라는 확인).\n'
      f'- log2 AR: 평균 {N.getj("eda/summary.json", "log2_ar_mean", "{:.2f}", 1)}, 중앙값 '
      f'{N.getj("eda/summary.json", "log2_ar_median", "{:.2f}", 1)}, 5~95% 범위 '
      f'{N.getj("eda/summary.json", "log2_ar_q05", "{:.2f}", 1)} ~ {N.getj("eda/summary.json", "log2_ar_q95", "{:.2f}", 1)}. '
      '세로로 긴 박스가 조금 더 많다(Fig 1).\n')
    rows = []
    for gr in AR_GROUPS:
        k = dict(aspect_ratio_group=gr)
        rows.append([GR_NAME[gr], n(E, 'n_objects', **k), n(E, 'n_images', **k), g(E, 'share', **k),
                     g(E, 'sharp_recall', **k), N.get(E, q(**k), 'median_bbox_area', '{:.0f}', 1)])
    w(table(['형태 그룹', '객체 수', '이미지 수', '비율 (%)', '선명 recall (%)', 'bbox 면적 중앙값 (px²)'], rows) + '\n')
    SX = 'eda/size_x_ar.csv'
    w('**크기와 형태가 섞여 있다(교란 변수).** 극단적인 형태일수록 작은 물체가 많고, 작은 물체는 원래 잘 못 찾는다. '
      f'예: 극가로형 중 small {n(SX, "n_objects", object_size_group="small", aspect_ratio_group="extreme_horizontal")}개의 '
      f'선명 recall은 {g(SX, "sharp_recall", object_size_group="small", aspect_ratio_group="extreme_horizontal")}%, '
      f'large는 {g(SX, "sharp_recall", object_size_group="large", aspect_ratio_group="extreme_horizontal")}%다. 그래서 '
      '형태 그룹끼리 recall 수준을 직접 비교하지 않고, **같은 객체의 0° vs 90° 차이(ΔR)** 를 주 지표로 쓴다(같은 객체끼리 '
      '비교하므로 크기·클래스가 상쇄된다). 그룹 간 ΔR 비교에는 크기 층별 분석과 크기·클래스 통제 GLM을 덧붙였다.\n')
    w(f'**클래스와 형태도 강하게 얽혀 있다.** 객체 30개 이상인 {N.getj("eda/class_ar_bias.json", "classes", "{:.0f}", 1)}개 '
      f'클래스에서 클래스 × 형태 그룹의 Cramér\'s V = {N.getj("eda/class_ar_bias.json", "cramers_v", "{:.2f}", 1)}'
      '(객체가 이미지 안에 묶여 있어 χ² p값은 참고용). 사람은 대부분 세로형, 차는 대부분 가로형이다. 그래서 "사람 vs 버스" 같은 '
      '클래스 간 비교 대신 **같은 클래스 안의 세로형 vs 가로형**(H4)을 따로 분석했다.\n')
    FC = 'eda/flip_candidates.csv'
    rows = []
    fc = pd.read_csv(os.path.join(rq3, FC))
    for c in ['person', 'car', 'chair', 'suitcase', 'motorcycle', 'elephant', 'cow', 'bus', 'bicycle', 'truck',
              'bottle', 'traffic light', 'train']:
        if c in set(fc.category_name):
            k = dict(category_name=c)
            rows.append([c, n(FC, 'n_vertical_type', **k), n(FC, 'n_horizontal_type', **k),
                         n(FC, 'sharp_det_vertical_type', **k), n(FC, 'sharp_det_horizontal_type', **k)])
    w('형태 반전 후보(세로형 AR<0.8, 가로형 AR>1.25; 우선 확인 클래스 포함):\n')
    w(table(['클래스', '세로형', '가로형', '세로형 중 선명 탐지', '가로형 중 선명 탐지'], rows) + '\n')
    w('- bottle, traffic light, train은 한쪽 형태가 거의 없어 COCO만으로는 형태 반전 비교가 불가능하다(표본 부족, 제거하지 않고 '
      '보고). bus·bicycle·truck도 한쪽이 30개 미만이다. 대안으로 AI 편집 이미지 실험을 준비했다(13절).\n'
      '- **박스 종횡비 ≠ 자세.** `eda/representative/person.png`(시드 고정 무작위 표본)를 눈으로 확인한 결과, '
      '가로형 사람 박스 6개 중 누운 사람은 1개뿐이고 나머지는 쪼그려 앉음, 화면 밖으로 잘림, 가려짐, 근접 촬영이었다(표본이 작아 '
      '비율을 일반화하지는 않는다). 그래서 "가로형 박스"를 "누운 사람"으로 부르지 않는다.\n')
    w('그림: `figures/fig1_log_ar_hist.png`(Fig 1), `eda/fig_eda_class_ar.png`(클래스별 AR), `eda/representative/*.png`(대표 이미지).\n')

    # ------------------------------------------------------------------ 6
    K = 'kernels/kernel_check.csv'
    w('## 6. 실험 설계 및 통제 변수\n')
    w('**조건.** 방향 4개(0°, 45°, 90°, 135°) × 길이 3개(11, 21, 31 px) × 방법 3개(블러 그대로, MobileNet 복원, Inception 복원) '
      '= 36개 run, 각 1000장. 선명 원본 결과는 질문 1의 run을 재사용했다.\n')
    w('**각도 정의(이미지 좌표, x 오른쪽, y 아래).** 0° = 수평(—), 45° = 왼쪽 위 ↔ 오른쪽 아래(\\), 90° = 수직(|), '
      '135° = 오른쪽 위 ↔ 왼쪽 아래(/). 선형 블러는 양방향 대칭이라 θ와 θ+180°는 같다. 커널 그림(`kernels/kernels.png`)에서 '
      '화살표와 실제 커널 방향이 일치함을 눈으로 확인했다.\n')
    w('**길이 정의.** 수평 L px 커널은 정확히 L 픽셀을 덮는다(끝점 ±(L−1)/2). 대각선도 유클리드 길이가 같다(√2배가 되지 않음). '
      f'2차 모멘트로 잰 유효 길이: 21 px에서 0° {g(K, "eff_length_px", "{:.3f}", 1, condition="dir_a000_l21")} px, '
      f'45° {g(K, "eff_length_px", "{:.3f}", 1, condition="dir_a045_l21")} px, '
      f'90° {g(K, "eff_length_px", "{:.3f}", 1, condition="dir_a090_l21")} px, '
      f'135° {g(K, "eff_length_px", "{:.3f}", 1, condition="dir_a135_l21")} px.\n')
    w('**커널 검증(12개 모두 통과, `kernels/kernel_check.csv`).** 합 = 1, 무게중심 = 중심 픽셀, 주축 각도 오차 0°, 델타 영상 '
      '시험 통과. 0°와 90° 커널은 정확히 전치 관계라서 **0° vs 90° 비교는 깨끗한 비교**다. 대각선 커널은 서브픽셀 '
      f'보간 때문에 블러와 수직 방향으로 표준편차 {g(K, "perp_std_px", "{:.2f}", 1, condition="dir_a045_l21")} px의 '
      '퍼짐이 조금 더 있다(0°/90°는 0). 그래서 대각선과 축 방향 사이의 recall 차이는 해석하지 않고, 45° vs 135°(퍼짐이 같음)를 '
      '대조군으로만 쓴다.\n')
    w('**그 밖에 고정한 것.** 블러는 원본 해상도에서 즉시 적용하고(경계는 reflect), 노이즈·JPEG·리사이즈 없음. 같은 원본에 '
      '모든 방향을 적용. 탐지 설정, 시드(0), cudnn deterministic, 매칭 규칙 동일. **GT 박스는 블러·복원·탐지 어디에도 쓰지 '
      '않고, 추론이 끝난 뒤 평가와 분석에만 썼다.**\n')
    SM = 'smoke/results.csv'
    w('**DeblurGAN-v2 BN 모드(설계 검토).** 원본 `predict.py`는 BatchNorm을 train 모드(이미지마다 통계 계산)로 둔다. '
      'eval 모드가 더 "정석"처럼 보여서 50장 smoke test로 비교했다(21 px 0°): MobileNet PSNR train '
      f'{g(SM, "psnr", "{:.2f}", 1, model_tag="v2_mobilenet", condition="dir_a000_l21")} dB vs eval '
      f'{g(SM, "psnr", "{:.2f}", 1, model_tag="v2_mobilenet_evalmode", condition="dir_a000_l21")} dB '
      f'(복원 없음 {g(SM, "psnr", "{:.2f}", 1, model_tag="none", condition="dir_a000_l21")} dB), recall train '
      f'{g(SM, "recall_c025", model_tag="v2_mobilenet", condition="dir_a000_l21")}% vs eval '
      f'{g(SM, "recall_c025", model_tag="v2_mobilenet_evalmode", condition="dir_a000_l21")}%. eval 모드에서는 복원 효과가 '
      '거의 사라져서, 질문 1·2와 같은 train 모드를 유지했다(가중치는 바뀌지 않는다, 기울기 계산 없음).\n')
    w('**실행.** 세 방법을 GPU 하나에서 동시에 실행했다(GPU 메모리 합계 약 3 GB). 그래서 이 문서의 처리 시간은 다른 프로세스와 '
      '자원을 나눈 값이라 질문 2의 시간 표와 비교하면 안 된다. 실행 명령과 시간은 부록 A.\n')

    # ------------------------------------------------------------------ 7
    w('## 7. 평가 지표와 수식\n')
    w('- **객체 탐지 여부**: 같은 클래스, IoU ≥ 0.5, score ≥ 0.25, 한 예측은 한 GT에만(점수 순 greedy), crowd GT는 무시 영역. '
      'COCOeval의 매칭 그대로라서 run마다 탐지된 객체 수의 합이 `results.csv`의 TP와 정확히 같다(36개 run 모두 확인, '
      '`object_level/consistency_check.csv`). 공식 mAP는 표준 COCOeval 값을 그대로 쓴다.\n'
      '- **두 모집단(섞지 않음)**: ① 전체 GT: 일반적인 recall. ② 선명 탐지 객체: 선명 원본에서 탐지된 객체만. 여기서 recall은 '
      '"블러 뒤에도 남은 비율"이고 실패는 블러 때문에 생긴 실패다.\n'
      '- **방향 격차** ΔR = Recall(0°) − Recall(90°). ΔR > 0이면 수직 블러가 더 해롭고, ΔR < 0이면 수평 블러가 더 해롭다. '
      'G = |ΔR|.\n'
      '- **형태 상호작용** I = ΔR(가로형 H+EH) − ΔR(세로형 EV+V).\n'
      '- **격차 감소** Gap Reduction = G(블러) − G(복원). 양수면 복원 뒤 격차가 줄었다. 둘 다 같이 떨어져도 줄어들 수 있으므로 '
      '절대 recall과 같이 본다.\n'
      '- **회복률** = (R복원 − R블러) / (R선명 − R블러). 분모가 0 이하이면 표시만 하고 값을 0이나 100%로 바꾸지 않는다. '
      '100% 초과나 음수도 그대로 적는다.\n'
      '- **객체 회복 확률** P(Recovered | 블러에서 놓침) = 복원 후 찾은 수 / 블러에서 놓친 수. **객체 손실 확률** P(Lost | 블러에서 '
      '찾음) = 복원 후 놓친 수 / 블러에서 찾은 수. 표에 분모를 함께 적는다.\n'
      '- **상대 블러 길이(RBL, 이 프로젝트에서 제안하는 지표이며 검증된 표준 지표가 아니다)**: '
      'RBL(θ) = L·√((cos θ / W)² + (sin θ / H)²), θ는 라디안. 0°이면 L/W, 90°이면 L/H. 축에 정렬된 박스에서는 45°와 135°의 RBL이 '
      '같다. 비교용으로 방향을 뺀 상대 길이 RBL_iso = L / √(W·H)도 쓴다. RBL은 크기 정보를 담고 있으므로 "RBL이 좋다"만으로 '
      '방향 효과를 주장하지 않는다. 방향의 기여는 RBL vs RBL_iso, 그리고 GLM의 방향 × AR 항으로 본다.\n'
      '- **부트스트랩**: 이미지 1000장을 복원 추출(이미지에 다항 가중치, B = 2000, 시드 고정)하고, 뽑힌 이미지의 모든 객체와 모든 '
      '조건을 함께 가져간다(쌍 비교 유지). 95% CI는 백분위수. p값은 (k+1)/(B+1) 방식이라 가장 작은 값이 약 0.001이다.\n'
      '- **판정**: CI가 0을 포함하지 않고 부호가 예측과 같으면 "일치", 반대면 "반대", 0을 포함하면 "판단 보류". 셀마다 다중비교 '
      '보정은 하지 않았다(주 검정 4개만 Holm 보정).\n')

    # ------------------------------------------------------------------ 8
    w('## 8. 실험 결과\n')
    w('### 8-1. 이미지 단위 지표(방향별 화질과 mAP)\n')
    rows = []
    for L in LENGTHS:
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            r = [f'{L} px', M_NAME[m]]
            for a in (0, 45, 90, 135):
                k = dict(model_tag=m, condition=f'dir_a{a:03d}_l{L}')
                r.append(f'{g(CM, "psnr", "{:.2f}", 1, **k)} / {g(CM, "map50_95", "{:.3f}", 1, **k)}')
            rows.append(r)
    w(table(['길이', '방법', '0°: PSNR / mAP50-95', '45°', '90°', '135°'], rows) + '\n')
    w(f'선명 원본 mAP50-95 = {N.get(CM, shq, "map50_95", "{:.3f}", 1)}. PSNR은 이미지별 값의 평균(dB). PSNR·SSIM·LPIPS의 CI와 '
      'mAP50·S/M/L은 `metrics/condition_metrics.csv`, 그림은 `figures/figS_image_metrics.png`.\n')
    k0, k9 = dict(model_tag='none', condition='dir_a000_l21'), dict(model_tag='none', condition='dir_a090_l21')
    m0, m9 = dict(model_tag='v2_mobilenet', condition='dir_a000_l21'), dict(model_tag='v2_mobilenet', condition='dir_a090_l21')
    i0, i9 = dict(model_tag='v2_inception', condition='dir_a000_l21'), dict(model_tag='v2_inception', condition='dir_a090_l21')
    w(f'- 같은 21 px라도 블러 이미지의 PSNR은 방향마다 다르다(0° {g(CM, "psnr", "{:.2f}", 1, **k0)} dB, 90° '
      f'{g(CM, "psnr", "{:.2f}", 1, **k9)} dB). 길이를 고정했기 때문에 생긴 차이이고, 보정하지 않았다(길이를 고정하는 설계).\n'
      f'- 복원 후에는 방향 차이가 커진다: MobileNet 0° {g(CM, "psnr", "{:.2f}", 1, **m0)} dB vs 90° '
      f'{g(CM, "psnr", "{:.2f}", 1, **m9)} dB, mAP50-95 {g(CM, "map50_95", "{:.3f}", 1, **m0)} vs '
      f'{g(CM, "map50_95", "{:.3f}", 1, **m9)}. Inception 0° {g(CM, "psnr", "{:.2f}", 1, **i0)} dB vs 90° '
      f'{g(CM, "psnr", "{:.2f}", 1, **i9)} dB, mAP50-95 {g(CM, "map50_95", "{:.3f}", 1, **i0)} vs '
      f'{g(CM, "map50_95", "{:.3f}", 1, **i9)}.\n')

    w('### 8-2. 전체 객체의 방향별 recall\n')
    rows = []
    for pop, pn in (('all_gt', '전체 GT'), ('sharp_detected', '선명 탐지 객체')):
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            r = [pn, M_NAME[m]]
            for a in (0, 45, 90, 135):
                r.append(g(REC, 'recall', population=pop, grouping='overall', group='all', method=m, blur_length=L0,
                           blur_angle=a))
            r.append(gap_cell(pop, 'all', m, L0, 'overall'))
            rows.append(r)
    w(f'21 px, recall (%). ΔR은 pp, [95% CI]. 전체 GT의 선명 recall = '
      f'{g(REC, "recall", population="all_gt", grouping="overall", group="all", method="sharp")}%.\n')
    w(table(['모집단', '방법', '0°', '45°', '90°', '135°', 'ΔR = 0° − 90°'], rows) + '\n')

    w('### 8-3. 형태 그룹별 방향 격차 (RQ3-1, RQ3-2)\n')
    w(f'21 px, 전체 GT. R은 recall(%), ΔR은 pp [95% CI]. 그림: Fig 2(`fig2_heatmap_L21.png`), Fig 3, Fig 5.\n')
    rows = []
    for gr in AR_GROUPS:
        r = [GR_NAME[gr], n(GAP, 'n_objects', population='all_gt', grouping='ar_group', group=gr, method='none',
                            blur_length=L0),
             g(GAP, 'sharp_recall', population='all_gt', grouping='ar_group', group=gr, method='none', blur_length=L0)]
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            kk = dict(population='all_gt', grouping='ar_group', group=gr, method=m, blur_length=L0)
            r.append(f'{g(GAP, "R_0", **kk)} / {g(GAP, "R_90", **kk)}')
            r.append(gap_cell('all_gt', gr, m, L0))
        rows.append(r)
    w(table(['형태 그룹', 'n', '선명 R', '블러 R0/R90', '블러 ΔR', 'MobileNet R0/R90', 'MobileNet ΔR',
             'Inception R0/R90', 'Inception ΔR'], rows) + '\n')
    w('세로형·가로형을 묶은 대비와 길이별 결과(전체 GT; 선명 탐지 객체 결과는 `statistics/contrasts.csv`):\n')
    rows = []
    for L in LENGTHS:
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            dv, _ = con('dR_vertical_type', 'all_gt', m, L)
            dh, _ = con('dR_horizontal_type', 'all_gt', m, L)
            ii, vi = con('I_interaction', 'all_gt', m, L)
            rows.append([f'{L} px', M_NAME[m], dv, dh, ii, vi])
    w(table(['길이', '방법', 'ΔR 세로형(EV+V)', 'ΔR 가로형(H+EH)', 'I = 가로형 − 세로형', 'H1 판정(I)'], rows) + '\n')
    rows = []
    for L in LENGTHS:
        m = 'none'
        a, va = con('H2_vertical_side', 'all_gt', m, L)
        b, vb = con('H2_horizontal_side', 'all_gt', m, L)
        rows.append([f'{L} px', a, va, b, vb])
    w('H2(극단형일수록 격차가 큰가), 블러 입력, 전체 GT:\n')
    w(table(['길이', 'ΔR(EV) − ΔR(V)', '판정(예측 < 0)', 'ΔR(EH) − ΔR(H)', '판정(예측 > 0)'], rows) + '\n')

    w('**크기 층별(교란 통제)**: 같은 크기 층 안에서 I를 다시 계산했다(블러, 21 px, 전체 GT).\n')
    rows = []
    for sz in ['small', 'medium', 'large']:
        r = [sz]
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            e, v = con('I_interaction', 'all_gt', m, L0, sz)
            r.append(f'{e} {v.replace("**", "")}')
        rows.append(r)
    w(table(['크기', '블러 I', 'MobileNet I', 'Inception I'], rows) + '\n')

    w('**크기·클래스를 통제한 로지스틱 GLM**(0°·90° 행만, detected ~ v90 × log2AR + log2 면적 + 클래스, 이미지 단위 '
      'cluster-robust SE). v90 × log2AR 계수가 음수면 "넓은 박스일수록 수직 블러에서 더 많이 놓친다"(H1/H2 방향).\n')
    rows = []
    for L in LENGTHS:
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            for spec in ('controlled', 'person_only'):
                kk = dict(population='all_gt', method=m, blur_length=L, spec=spec, term='v90:log2ar')
                rows.append([f'{L} px', M_NAME[m], '전체(클래스 통제)' if spec == 'controlled' else 'person만',
                             est_ci(GLM, 'coef', 'ci_lo', 'ci_hi', '{:+.3f}', 1, **kk),
                             g(GLM, 'odds_ratio', '{:.3f}', 1, **kk), n(GLM, 'n_rows', **kk), verdict(GLM, **kk)])
    w(table(['길이', '방법', '범위', 'v90×log2AR 계수 [95% CI]', '오즈비', '행 수', '판정(예측 < 0)'], rows) + '\n')

    w('### 8-4. 디블러링 전후 격차 (RQ3-3)\n')
    rows = []
    for t in ['v2_mobilenet', 'v2_inception']:
        for L in LENGTHS:
            a, va = con('H3_absI_blur_minus_absI_restored', 'all_gt', t, L)
            b, vb = con('H3_overall_G_reduction', 'all_gt', t, L)
            rows.append([M_NAME[t], f'{L} px', a, va, b, vb])
    w('전체 GT, pp [95% CI]. 양수 = 복원 뒤 격차가 줄었다.\n')
    w(table(['복원', '길이', '|I|블러 − |I|복원', '판정', 'G블러 − G복원 (전체 객체)', '판정'], rows) + '\n')
    w('형태 그룹별 격차 감소와 절대 recall(21 px, 전체 GT):\n')
    rows = []
    for gr in AR_GROUPS:
        for t in ['v2_mobilenet', 'v2_inception']:
            kk = dict(population='all_gt', grouping='ar_group', group=gr, restorer=t, blur_length=L0)
            rows.append([GR_NAME[gr], M_NAME[t], f'{g(RED, "R_blur_0", **kk)} / {g(RED, "R_blur_90", **kk)}',
                         f'{g(RED, "R_rest_0", **kk)} / {g(RED, "R_rest_90", **kk)}',
                         f'{g(RED, "G_blur", "{:.1f}", **kk)} → {g(RED, "G_rest", "{:.1f}", **kk)}',
                         est_ci(RED, 'gap_reduction', 'gap_reduction_ci_lo', 'gap_reduction_ci_hi', **kk)])
    w(table(['형태 그룹', '복원', '블러 R0/R90', '복원 R0/R90', 'G (pp) 블러 → 복원', 'Gap Reduction (pp)'], rows) + '\n')
    w('회복률과 객체 단위 회복·손실 확률(21 px, 전체 GT, 전체 객체):\n')
    rows = []
    for t in ['v2_mobilenet', 'v2_inception']:
        for a in (0, 45, 90, 135):
            kr = dict(population='all_gt', grouping='overall', group='all', restorer=t, blur_length=L0, blur_angle=a)
            flag = N.get(RR, q(**kr), 'flag', mapping=RR_FLAG)
            rows.append([M_NAME[t], f'{a}°', est_ci(RR, 'recovery_rate', 'rr_ci_lo', 'rr_ci_hi', '{:.1f}', **kr) +
                         (f' ({flag})' if flag else ''),
                         f'{g(TR, "P_recover", **kr)} ({n(TR, "Recovered", **kr)}/{n(TR, "P_recover_den", **kr)})',
                         f'{g(TR, "P_loss", **kr)} ({n(TR, "Lost", **kr)}/{n(TR, "P_loss_den", **kr)})'])
    w(table(['복원', '방향', '회복률 (%) [95% CI]', '회복 확률 % (회복/블러에서 놓침)', '손실 확률 % (손실/블러에서 찾음)'],
            rows) + '\n')
    w('형태 그룹·길이별 전체 표: `metrics/recovery_rate.csv`, `metrics/transition_probs.csv`(Maintained/Recovered/Lost/Failed 개수 포함).\n')

    w('### 8-5. 상대 블러 길이 RBL (RQ3-5)\n')
    if have_models:
        rows = []
        for mdl, lab in [('M0_intercept', '절편만'), ('A_abs_length', 'A: log2 L'), ('S_area_only', '대조: log2 면적만'),
                         ('A2_abs_length_plus_area', '대조: log2 L + log2 면적'),
                         ('B_iso_rel_length_no_direction', '대조: log2 L/√(WH) (방향 없음)'),
                         ('B_rbl', 'B: log2 RBL'), ('B2_rbl_plus_area', 'B + log2 면적'),
                         ('B3_rbl_plus_iso', 'B + L/√(WH)'),
                         ('C_noint_full_without_direction_x_AR', 'C에서 방향×AR 뺌'), ('C_full', 'C: 전체(방향×AR, 클래스 포함)'),
                         ('C_full_plus_rbl', 'C + RBL')]:
            kk = dict(population='sharp_detected', method='none', model=mdl)
            rows.append([lab, g(MOD, 'oof_auc', '{:.3f}', 1, **kk), g(MOD, 'oof_logloss', '{:.4f}', 1, **kk),
                         f'{g(MOD, "auc_mean", "{:.3f}", 1, **kk)} ± {g(MOD, "auc_sd", "{:.3f}", 1, **kk)}'])
        kk = dict(population='sharp_detected', method='none', model='B_rbl')
        w(f'선명 탐지 객체, 블러 입력 12조건(행 {n(MOD, "n_rows", **kk)}개, 객체 {n(MOD, "n_objects", **kk)}개, 이미지 '
          f'{n(MOD, "n_images", **kk)}장, 실패 {n(MOD, "n_failures", **kk)}건). 이미지 ID 기준 GroupKFold(5), out-of-fold '
          '예측으로 평가(같은 이미지·객체가 학습과 평가에 동시에 들어가지 않음).\n')
        w(table(['모형', 'OOF AUC', 'OOF log loss', '폴드 AUC 평균 ± SD'], rows) + '\n')
        rows = []
        for a, b, lab in [('B_rbl', 'A_abs_length', 'B(RBL) − A(절대 L)'),
                          ('B_rbl', 'B_iso_rel_length_no_direction', 'B(RBL) − 방향 없는 상대 길이'),
                          ('B_rbl', 'S_area_only', 'B(RBL) − 면적만'),
                          ('B2_rbl_plus_area', 'A2_abs_length_plus_area', 'RBL+면적 − L+면적'),
                          ('B3_rbl_plus_iso', 'B_iso_rel_length_no_direction', '(RBL + 방향 없는 상대 길이) − 방향 없는 상대 길이'),
                          ('C_full', 'C_noint_full_without_direction_x_AR', 'C − C(방향×AR 없음)'),
                          ('C_full_plus_rbl', 'C_full', '(C + RBL) − C')]:
            for m in ['none', 'v2_mobilenet', 'v2_inception']:
                kk = dict(population='sharp_detected', method=m, model_a=a, model_b=b)
                rows.append([lab, M_NAME[m], est_ci(MDIFF, 'logloss_a_minus_b', 'ci_lo', 'ci_hi', '{:+.4f}', 1, **kk),
                             N.get(MDIFF, q(**kk), 'better', mapping=MODEL_SHORT)])
        w('모형 간 out-of-fold log loss 차이(음수 = 앞 모형이 더 좋음, 이미지 부트스트랩 95% CI). 블러 입력 외에 복원 입력의 '
          '"복원 후 실패"도 같은 방식으로 비교했다:\n')
        w(table(['비교', '입력', 'log loss 차이 [95% CI]', '더 좋은 모형'], rows) + '\n')
    else:
        w('**미완료**: 12조건이 모두 끝나야 모형 비교를 한다.\n')
    w('그림: Fig 6(`fig6_failure_vs_rbl.png`; 복원 입력은 `fig6_failure_vs_rbl_restored.png`). 가로축을 절대 길이 L, '
      '방향 없는 상대 길이, RBL로 바꿔 가며 방향별 실패율 곡선이 얼마나 겹치는지 본다.\n')

    w('### 8-6. 같은 클래스 안의 형태 반전 (RQ3-4)\n')
    fl = pd.read_csv(os.path.join(rq3, FLIP))
    cats = fl[(fl.population == 'sharp_detected') & (fl.method == 'none') & (fl.blur_length == L0)].sort_values(
        'n_pairs', ascending=False).category.tolist()
    rows = []
    for c in cats:
        for m in ['none', 'v2_mobilenet', 'v2_inception']:
            kk = dict(population='sharp_detected', category=c, method=m, blur_length=L0)
            rows.append([c, n(FLIP, 'n_pairs', **kk), M_NAME[m],
                         est_ci(FLIP, 'dR_V', 'dR_V_ci_lo', 'dR_V_ci_hi', **kk),
                         est_ci(FLIP, 'dR_H', 'dR_H_ci_lo', 'dR_H_ci_hi', **kk),
                         est_ci(FLIP, 'flip', 'flip_ci_lo', 'flip_ci_hi', **kk), verdict(FLIP, **kk)])
    w('선명 탐지 객체, 21 px. 같은 클래스의 세로형(AR<0.8)과 가로형(AR>1.25) 객체를 log2 면적 기준 1:1 최근접 매칭'
      '(caliper 0.5, 비복원)했고, 매칭 쌍이 10개 이상인 클래스만 분석했다. 매칭 전후 log2 면적의 표준화 평균차(SMD)는 '
      f'`statistics/flip_matching_balance.csv`에 있다(예: person {g(BAL, "smd_log2_area_before", "{:+.2f}", 1, population="sharp_detected", category="person")} → '
      f'{g(BAL, "smd_log2_area_after", "{:+.3f}", 1, population="sharp_detected", category="person")}, car '
      f'{g(BAL, "smd_log2_area_before", "{:+.2f}", 1, population="sharp_detected", category="car")} → '
      f'{g(BAL, "smd_log2_area_after", "{:+.3f}", 1, population="sharp_detected", category="car")}). 그림: Fig 7.\n')
    w(table(['클래스', '쌍', '방법', 'ΔR 세로형', 'ΔR 가로형', 'flip = 가로형 − 세로형', '판정(예측 > 0)'], rows) + '\n')
    w(f'- 쌍이 {fl[(fl.population == "sharp_detected") & (fl.blur_length == L0) & fl.category.isin(cats)].n_pairs.min()}~'
      f'{fl[(fl.population == "sharp_detected") & (fl.blur_length == L0) & fl.category.isin(cats)].n_pairs.max()}개라 CI가 넓다. 클래스 여러 개 × 방법 3개를 비교했으므로 하나쯤 "일치"나 "반대"가 나와도 우연일 수 있다.\n'
      '- 전체 GT 모집단 결과와 쌍이 10개 미만인 클래스(motorcycle, cow, bus, bicycle 등)는 `statistics/flip_within_class.csv`, '
      '`flip_matching_balance.csv`에 있다.\n')

    w('### 8-7. 정성 비교 이미지\n')
    cc = pd.read_csv(os.path.join(rq3, 'examples', 'case_counts.csv'))
    rows = [[r.rule, n('examples/case_counts.csv', 'n_objects', rule=r.rule)] for r in cc.itertuples()]
    w('규칙으로 사례를 정하고, 규칙을 만족하는 객체 중에서 시드를 고정해 무작위로 하나씩 골랐다(손으로 고르지 않음). 아래는 '
      '규칙별 해당 객체 수(선명 탐지, 박스 두 변 ≥ 48 px, 21 px)라서 사례가 얼마나 흔한지 같이 볼 수 있다. 그림은 '
      '`examples/case_<규칙>.png`(Sharp, H 블러, V 블러, H+MobileNet, V+MobileNet, H+Inception, V+Inception 순; GT는 흰 점선, '
      '매칭된 예측은 실선, 놓친 경우 가장 가까운 같은 클래스 후보는 점선).\n')
    w(table(['규칙', '해당 객체 수'], rows) + '\n')
    w('- consistent_* 는 가설과 맞는 사례, contrary_* 는 반대 사례다. 같은 조건에서 두 종류의 개수를 비교하면 가설 방향이 '
      '얼마나 우세한지 대략 볼 수 있다(통계 판단은 8-3절).\n'
      '- 정성 이미지는 실험과 같은 코드로 다시 만들었고, 다시 만든 이미지의 PSNR이 실험 기록과 0.01 dB 이내로 같은지 확인했다'
      '(`examples/regeneration_check.csv`).\n')
    return S, pipe, ai_done, have_models


from make_rq3_results_md_rest import rest  # noqa: E402  (sections 9-15 and appendices)


if __name__ == '__main__':
    S, pipe, ai_done, have_models = main()
    S += rest(sys.modules[__name__], pipe, ai_done, have_models)
    open(os.path.join(OUT, 'RQ3_RESULTS.md'), 'w').write('\n'.join(S) + '\n')
    N.save(os.path.join(OUT, 'RQ3_numbers.json'))
    print(f'RQ3_RESULTS.md written; {len(N.items)} numbers registered')
