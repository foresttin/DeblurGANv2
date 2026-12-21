"""Build experiments/rq4/RQ4_RESULTS.md (Korean, for an undergraduate presentation).
Every result number is read from the RQ4 CSV/JSON files through rq4_numcheck.Numbers, which records its source;
scripts/rq4_numcheck.py re-derives all of them and rejects any decimal number in the document without a source.
Which comparisons are written and the interpretation sentences were written by a person with the AI assistant;
numbers and verdicts come from the data (rules: RQ4_EXPERIMENT_PLAN.md + RQ4_RUN_NOTES.md section 5).
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq4_common import BB_NAME, CMP_TYPES, NAME, NAME_KO, RQ4, compound  # noqa: E402
from rq4_numcheck import Numbers  # noqa: E402

N = Numbers()
RM, DM, VS = 'metrics/run_metrics.csv', 'metrics/direction_metrics.csv', 'metrics/vs_standard.csv'
PT, FC, HY = 'statistics/primary_tests.csv', 'statistics/five_category.csv', 'statistics/hypotheses.csv'
H4F, H6F, H7F, H7S = 'statistics/h4_order.csv', 'statistics/h6_cells.csv', 'statistics/h7_comparisons.csv', \
    'statistics/h7_spearman.csv'
CP, SVC, GD, IA = 'metrics/compound.csv', 'metrics/single_vs_compound.csv', 'metrics/group_direction.csv', \
    'metrics/interaction_I.csv'
TR, SH = 'metrics/transitions.csv', 'metrics/sharp_original.csv'
LS, LENV = 'latency/latency_summary.csv', 'latency/environment.json'
CAL = 'calibration/calibration_steps.csv'
OL_CK = 'object_level/consistency_check.csv'
SMK_U, SMK_R, SMK_T = 'smoke/unit_checks.csv', 'smoke/repro_compare.csv', 'smoke/throughput.csv'
EXC, EXR = 'examples/case_counts.csv', 'examples/regeneration_check.csv'
BBS = ['mob', 'inc']
M_ALL = ['0', 'A', 'B', 'C', 'D', 'E', 'F']
M_LBL = {m: f'{m} {NAME_KO[m]}' if m != '0' else '0 블러만' for m in M_ALL}


def q(**k):
    return ' and '.join(f'{a}=={b!r}' if isinstance(b, str) else f'{a}=={b}' for a, b in k.items())


def g(f, col='est', fmt='{:.1f}', scale=100, **k):
    return N.get(f, q(**k), col, fmt, scale)


def gi(f, col, **k):
    return N.get(f, q(**k), col, '{:.0f}', 1)


def eci(f, fmt='{:+.1f}', scale=100, est='est', lo='lo', hi='hi', **k):
    return f'{g(f, est, fmt, scale, **k)} [{g(f, lo, fmt, scale, **k)}, {g(f, hi, fmt, scale, **k)}]'


def pv(f, col='p', **k):
    return N.get(f, q(**k), col, 'p3', 1)


def txt(f, col, mapping=None, **k):
    return N.get(f, q(**k), col, mapping=mapping)


def table(header, rows, align=None):
    esc = lambda c: str(c).replace('\\|', '|').replace('|', '\\|')  # escape '|' once, even if already escaped
    if align is None:  # right-align a column only if every non-empty cell starts like a number
        import re
        num = re.compile(r'^\**[-+−]?(\d|\[|< )')
        align = ['---'] + ['--:' if all(num.match(str(r[j])) for r in rows if str(r[j]).strip()) else '---'
                           for j in range(1, len(header))]
    out = ['| ' + ' | '.join(esc(h) for h in header) + ' |', '|' + '|'.join(align) + '|']
    out += ['| ' + ' | '.join(esc(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def raw(f, query, col):
    """value for program logic only (choosing a sentence); never printed without N.get"""
    return N.value(f, query, col)


# ======================================================================================== static sections
def sec_head(w, status_rows):
    w('# RQ4 결과: 회전 기반 추론 전략으로 DeblurGAN-v2의 방향별 복원 편향을 줄일 수 있는가\n')
    w('이 문서는 `scripts/make_rq4_results_md.py`가 `experiments/rq4/` 아래 CSV에서 숫자를 읽어 만든다. 문서의 소수는 '
      '모두 출처(파일, 행 조건, 열)가 `RQ4_numbers.json`에 기록되어 있다. `scripts/rq4_numcheck.py`가 원본 CSV에서 다시 '
      '계산해 일치하는지 검사하고, 출처가 없는 소수가 있으면 실패로 처리한다. 해석 문장은 사람이 AI의 도움을 받아 썼다. '
      '가설·주 검정·판정 규칙은 GPU 결과를 보기 전에 `RQ4_EXPERIMENT_PLAN.md`에 고정했다(SHA-256은 `plan_lock.json`). '
      '계획서가 정하지 않은 세부 규칙도 결과를 보기 전에 `RQ4_RUN_NOTES.md` 5절에 적었다.\n')
    w('**진행 상태**\n')
    w(table(['항목', '상태'], status_rows) + '\n')


def sec1(w):
    w('## 1. 연구 배경 및 RQ3와의 연결\n')
    a0 = dict(dataset='eval', length=21, population='all')
    rows = []
    for m, lab in (('0', '블러만'), ('A', '표준 복원 A'), ('B', '90° 회전 복원 B')):
        for bb in BBS:
            if m == '0' and bb == 'inc':
                continue
            rows.append([lab + ('' if m == '0' else f' ({BB_NAME[bb]})'), g(DM, backbone=bb, method=m, stat='R0', **a0),
                         g(DM, backbone=bb, method=m, stat='R90', **a0),
                         eci(DM, backbone=bb, method=m, stat='dR', **a0)])
    w('RQ3에서는 COCO val2017 1,000장(평가 대상 GT 7,574개)에 방향이 정해진 선형 모션 블러를 넣었다. 그리고 YOLO11n의 '
      '탐지율(recall)이 블러 방향과 물체 모양에 따라 어떻게 달라지는지 보았다. 이 과정에서 예상하지 못한 사실이 나왔다. '
      '블러만 있을 때는 수평(0°) 블러와 수직(90°) 블러의 피해가 비슷했다. 그런데 DeblurGAN-v2로 복원하면 **수평 블러는 '
      '잘 복구되고 수직 블러는 덜 복구되어** 방향 격차가 오히려 커졌다. 입력을 90° 돌려서 복원하고 다시 돌려 놓으면 '
      '격차의 부호가 뒤집혔다. 아래 표는 RQ3의 결과 파일을 RQ4의 분석 코드로 다시 계산한 값이다(21 px, 전체 GT, '
      '괄호 안은 95% CI).\n')
    w(table(['방법', '0° recall (%)', '90° recall (%)', 'ΔR = R0° − R90° (pp)'], rows) + '\n')
    w('- 이 관찰은 "복원 모델이 입력의 방향에 민감하다"는 것을 보여 준다. 다만 그 원인이 학습 데이터의 방향 편향인지, '
      '모델 구조인지는 이 결과만으로 알 수 없다. 이 문서도 원인을 단정하지 않는다.\n'
      '- RQ4는 이 민감성을 **모델을 다시 학습하지 않고 추론 방법만 바꿔서** 활용할 수 있는지 묻는다. 예를 들어 원래 방향의 '
      '복원과 90° 돌린 복원을 섞거나(TTA), 한 번 복원한 뒤 돌려서 한 번 더 복원하는(Sequential) 방식이다.\n'
      '- **중요한 한계.** RQ4 질문은 RQ3 결과를 보고 만들었다. 그래서 같은 1,000장에서 한 RQ4 실험은 후속 탐색적 분석이다. '
      '이 한계를 보완하려고, RQ1~RQ3 어디에도 쓰지 않은 COCO 이미지 791장을 **독립 holdout**으로 따로 두고 주 검정을 '
      '한 번 더 했다(7절, 18절).\n')


def sec2(w):
    w('## 2. 연구 질문\n')
    w('**RQ4.** 회전 기반 추론 전략은 DeblurGAN-v2의 방향별 객체 탐지 성능 불균형을 완화하면서 전체 객체 탐지 성능을 '
      '개선할 수 있는가?\n')
    w('- RQ4-1. 기본 복원과 90° 회전 복원을 결합하는 TTA가 방향별 성능 편향을 완화하는가?\n'
      '- RQ4-2. 기본 복원 뒤 이미지를 90° 돌려 다시 복원하는 순차 방식이 기존 단일 복원보다 효과적인가?\n'
      '- RQ4-3. 회전 순차 복원의 효과는 GAN을 단순히 두 번 적용하는 효과와 구분되는가?\n'
      '- RQ4-4. 순차 복원에서 적용 순서가 달라지면 결과가 달라지는가?\n'
      '- RQ4-5. 회전 기반 복원의 효과는 블러 방향·강도, 객체 형태, 백본에 따라 달라지는가?\n'
      '- RQ4-6. 회전 순차 복원은 단일 방향 블러보다 복합 방향 블러에서 더 효과적인가?\n'
      '- RQ4-7. GAN을 반복 적용하면 과도한 선명화, 가짜 질감, 원본 정보 손실 같은 부작용이 생기는가?\n')


def sec3(w):
    w('## 3. 연구 가설\n')
    w('가설은 확인할 대상이다. 결과를 본 뒤 가설, 주 지표, 판정 기준을 바꾸지 않았다. 반대 결과도 그대로 적는다.\n')
    w(table(['가설', '내용', '구분', '판정에 쓰는 수치(사전 고정)'], [
        ['H1', 'Rotation TTA(C)는 표준 복원(A)보다 수평·수직 recall 격차의 절댓값 \\|ΔR\\|을 줄인다', '주 가설',
         'P1: \\|ΔR_A\\| − \\|ΔR_C\\| > 0'],
        ['H2', 'Rotation Sequential(E)은 A보다 4방향 평균 recall을 높인다', '주 가설', 'P2: 평균 recall E − A > 0'],
        ['H3', 'E는 단순 반복 복원 Double Standard(D)보다 평균 recall이 높다', '주 가설', 'P3: 평균 recall E − D > 0'],
        ['H4', '순차 복원의 순서(E vs F)에 따라 방향별 성능이 달라진다', '탐색적', 'ΔR(E) − ΔR(F)의 CI'],
        ['H5', 'E의 개선량(E − A)은 단일 방향 블러보다 복합 방향 블러에서 더 크다', '주 가설',
         'P5: (E − A)복합 − (E − A)단일 > 0 (손상 수준을 맞춘 복합 블러)'],
        ['H6', '반복 복원(D, E, F)은 선명 이미지·약한 블러(11 px)에서 A보다 성능을 떨어뜨린다', '탐색적', '12칸, 예측 < 0'],
        ['H7', '화질 지표 개선이 탐지 성능 개선으로 반드시 이어지지는 않는다', '탐색적', 'ΔPSNR과 Δrecall의 부호가 반대로 '
         '유의한 비교가 있는가'],
    ]) + '\n')
    w('**주 검정(사전 고정).** 21 px에서 두 백본 각각 P1~P5를 검정한다(10개). 이 10개를 한 묶음으로 Holm 보정한다. '
      'P4(E vs C의 최악 방향 recall)는 요청서가 정한 주 비교지만, 대응하는 방향 가설이 없다. 그래서 양측 검정으로 하고 '
      '"E 우위 / C 우위 / 차이 불분명"으로만 보고한다. holdout에서는 P1~P4를 다시 검정한다(8개, 별도 Holm 묶음).\n')
    w('**판정 규칙(사전 고정).**\n'
      '- 검정 하나: Holm 보정 p < 0.05이고 부호가 예측과 같으면 "일치", 반대 부호면 "반대", 그 밖은 "판단 보류"다.\n'
      '- 가설 하나: 해당하는 칸을 모두 모아 센다.\n'
      '  - 모든 칸이 일치 → **지지**\n'
      '  - 일치 ≥ 1이고 반대 0 → **부분 지지**\n'
      '  - 일치와 반대가 섞임 → **부분 지지(엇갈림)**\n'
      '  - 일치 0이고 반대 ≥ 1 → **가설과 반대**\n'
      '  - 모두 판단 보류 → **판단 보류**\n'
      '- H1~H3은 eval1000 2칸 + holdout 2칸, H5는 eval1000 2칸이다. H4·H6·H7의 칸은 19절에 있다.\n'
      '- 통계적으로 유의하지 않은 차이를 "같다"나 "유지됐다"고 부르지 않는다. "유지"는 95% CI 전체가 ±1 pp 안에 있을 '
      '때만 쓴다(동등성 범위).\n')


def sec4_6(w):
    w('## 4. TTA의 개념과 작동 원리\n')
    w('**Test-Time Augmentation(TTA)** 은 학습이 끝난 모델을 그대로 두고, *추론할 때* 입력을 여러 방식으로 바꿔 넣은 뒤 '
      '그 출력들을 합치는 방법이다. 흔한 예는 좌우 반전 이미지와 원본 이미지의 예측을 평균하는 것이다. 모델이 특정 '
      '방향이나 위치에 치우쳐 있다면, 바꾼 입력에서는 그 치우침이 다른 쪽으로 나타난다. 그래서 평균하면 치우침이 '
      '상쇄될 수 있다.\n')
    w('이번 실험의 Rotation TTA(C)는 다음과 같다.\n')
    w('```\n'
      'C(x) = 0.5 · G(x) + 0.5 · R⁻¹(G(R(x)))\n'
      '```\n')
    w('- G는 DeblurGAN-v2 생성기 한 번, R은 90° 반시계 회전(`np.rot90`, 보간이 없어 정확함), R⁻¹은 되돌리는 회전이다.\n'
      '- 첫 번째 가지는 블러 이미지를 그대로 복원한다(A와 같음).\n'
      '- 두 번째 가지는 블러 이미지를 90° 돌려 복원하고 다시 돌려 놓는다(B와 같음). 회전하면 수직 블러가 수평 블러가 되므로, '
      '모델 입장에서는 "잘 복원하던 방향"이 바뀐다.\n'
      '- 두 결과를 픽셀마다 같은 비율(0.5:0.5)로 평균한다. 가중치는 고정했고 결과를 보고 조정하지 않았다. 평균은 '
      '양자화 전의 실수 값에서 하고, 마지막에 한 번만 8비트로 바꾼다.\n'
      '- 두 가지는 **병렬**이다. 둘 다 같은 블러 이미지 x에서 출발하고 서로의 결과를 쓰지 않는다(smoke test 3번 검증).\n')
    w('## 5. 순차 복원 아이디어 및 작동 원리\n')
    w('**Rotation Sequential(E, 이 프로젝트에서 제안한 방법)** 은 한 번 복원한 결과를 90° 돌려 한 번 더 복원한다.\n')
    w('```\n'
      'E(x) = R⁻¹(G(R(G(x))))      ← 1차: 원래 방향으로 복원,  2차: 90° 돌려서 복원한 뒤 되돌림\n'
      'F(x) = G(R⁻¹(G(R(x))))      ← 순서를 바꾼 대조군(Reverse): 1차가 회전 복원, 2차가 원래 방향 복원\n'
      'D(x) = G(G(x))              ← 회전 없이 두 번 복원하는 대조군(Double Standard)\n'
      '```\n')
    w('- 아이디어: RQ3에서 표준 복원은 수평 블러를 잘 지우고 수직 블러는 덜 지웠다. 그렇다면 1차 복원 뒤 남은 수직 성분을 '
      '돌려서 "수평"으로 만들어 주면, 2차 복원이 그 성분을 더 잘 지울 수 있지 않을까 하는 기대다.\n'
      '- 이것은 가설이다. 실제로 생성기가 방향별 성분을 따로 분리해 지우는지는 이 실험으로 확인할 수 없고, 그렇게 '
      '주장하지도 않는다. 확인하는 것은 최종 탐지 성능이다.\n'
      '- 2차 입력은 1차 출력의 **실수(float32) 값 그대로**다. 중간에 8비트로 바꾸거나 JPEG로 저장하지 않는다(검증 7번). '
      '생성기 출력은 이미 [−1, 1] 범위라 다시 정규화하지 않는다(검증 8, 9번).\n'
      '- **왜 D와 F가 필요한가.** E가 A보다 좋아졌다면 이유가 두 가지일 수 있다. ① "돌려서" 좋아진 것인지, ② 그냥 '
      '"두 번" 돌려서 좋아진 것인지다. D는 회전 없이 두 번 복원하므로, E − D가 회전의 몫을 보여 준다(H3). F는 같은 두 '
      '연산을 순서만 바꾼 것이므로, E − F가 순서의 영향을 보여 준다(H4).\n'
      '- 이런 반복·회전 추론이 기존 문헌에 이미 있는지는 체계적으로 조사하지 않았다. 그래서 이 문서는 E를 '
      '"새로운 알고리즘"이라고 부르지 않고, "이 프로젝트에서 제안해 검증한 추론 방식"이라고만 부른다.\n')
    w('## 6. TTA와 Sequential의 차이\n')
    w(table(['구분', 'Rotation TTA (C)', 'Rotation Sequential (E)'], [
        ['구조', '병렬: 두 복원을 따로 한 뒤 평균', '직렬: 1차 결과를 돌려 2차 입력으로 사용'],
        ['2차 생성기의 입력', '원래 블러 이미지(돌린 것)', '1차로 복원된 이미지(돌린 것)'],
        ['기대 효과', '방향 치우침을 평균으로 상쇄(격차 감소)', '남은 블러를 다른 방향에서 한 번 더 제거(성능 향상)'],
        ['위험', '두 결과가 다르면 평균이 흐려질 수 있음', 'GAN을 두 번 거치며 가짜 질감·과선명화가 누적될 수 있음'],
        ['생성기 호출', '2회(서로 독립, 병렬화 가능)', '2회(앞 결과가 필요해 순서대로만 가능)'],
        ['대조군', 'A, B(각 가지 단독)', 'D(회전 없는 반복), F(순서 반대)'],
    ]) + '\n')
    w('그림 1(`figures/fig1_pipelines.png`)은 여섯 방법의 처리 과정을 한 장에 비교한다.\n')


def sec7(w, env):
    w('## 7. 실험 데이터 및 환경\n')
    w(table(['항목', '내용'], [
        ['테스트(발견) 데이터', 'eval1000: COCO val2017 1,000장, crowd를 뺀 GT 7,574개(RQ1~RQ3와 같은 이미지·GT)'],
        ['독립 holdout', 'COCO val2017에서 non-crowd 주석이 있고 RQ1~RQ3의 평가·미세조정·보정 어디에도 쓰지 않은 이미지 **전부** '
         '791장(GT 5,906개). 세 집합과의 ID 중복 0건(`data/id_check.json`). 선정 기준과 평가 조건은 계획서에 먼저 고정했다'],
        ['복합 블러 길이 보정', 'RQ1의 calib 200장(테스트·holdout과 겹치지 않음)'],
        ['탐지기', 'YOLO11n, imgsz 640, conf 0.001(mAP용), NMS IoU 0.7, max_det 300'],
        ['탐지 성공 판정', '같은 클래스, IoU ≥ 0.5, score ≥ 0.25, COCOeval 일대일 매칭, crowd 무시(RQ3와 같음)'],
        ['복원 모델', 'DeblurGAN-v2 FPN-MobileNet, FPN-Inception-ResNet-v2 공개 가중치(변경·재학습 없음)'],
        ['생성기 동작', '원본 `predict.py`와 같은 train 모드 정규화, `torch.no_grad()`, 배치 1, 32 배수 0 패딩'],
        ['GPU / 소프트웨어', f'{env["gpu"]}, PyTorch `{env["torch"]}`, CUDA `{env["cuda"]}`, cuDNN `{env["cudnn"]}`'],
        ['시드', '0(블러·부트스트랩·사례 선정), cudnn deterministic'],
    ]) + '\n')


def sec8(w, cal_rows, target):
    w('## 8. 실험 설계와 변수 통제\n')
    w('**세 가지 실험.**\n')
    w(table(['실험', '블러', '방법', '데이터', 'run 수'], [
        ['Exp1 단일 방향', '0°/45°/90°/135° × 11/21/31 px(RQ3와 같은 커널)', '0, A~F × 두 백본', 'eval1000', '12 조건'],
        ['Exp2 복합 방향', '0°+90°, 45°+135°, 0°+45°, 90°+45° × 두 가지 길이 설정', '0, A~F × 두 백본', 'eval1000', '8 조건'],
        ['Exp3 과복원', '블러 없음(선명 원본)', 'A~F × 두 백본(+선명 원본)', 'eval1000', '1 조건'],
        ['Holdout', '21 px 4방향 + 선명 원본', '0, A, C, D, E × 두 백본', 'holdout 791', '5 조건'],
    ]) + '\n')
    w('**복합 블러 만들기.** 두 커널을 하나로 합치지 않고, 실수 이미지에 첫 커널을 적용한 뒤 그 결과에 두 번째 커널을 '
      '적용한다. 반올림은 마지막에 한 번만 한다. 순서만 바꾼 조건(예: 90°→0°)은 따로 만들지 않았다. 순서를 바꿨을 때 '
      '이미지 내부의 차이는 약 1e-5 수준이었고, 차이는 경계 픽셀에서만 생겼다(`RQ4_RUN_NOTES.md` 2절).\n')
    w('**두 가지 길이 설정.**\n'
      '- (i) 같은 길이 21 + 21 px: 손상이 더해지는 정도를 보는 용도다. 손상이 단일 21 px보다 커서 단일 블러와 직접 '
      '비교하기 어렵다.\n'
      '- (ii) **PSNR 맞춤(주 비교)**: 보정용 200장에서 복합 블러의 평균 PSNR이 단일 21 px 블러의 평균 PSNR과 같아지도록 '
      '단계별 길이를 정했다. 테스트 이미지의 성능은 보지 않았다.\n')
    w(f'목표 PSNR(보정용 200장에서 단일 21 px 4방향 블러의 평균)은 {target} dB다.\n')
    w(table(['복합 종류', 'PSNR 맞춤 단계 길이 (px)', '보정 PSNR − 목표 (dB)', '21 + 21 px의 보정 PSNR (dB)'], cal_rows) + '\n')
    w('- 같은 PSNR이 같은 정보 손실을 뜻하지는 않는다. PSNR은 픽셀 오차의 평균일 뿐이라, 물체 윤곽이 어느 방향으로 '
      '번졌는지는 반영하지 않는다. 그래서 "손상 수준을 맞췄다"는 말은 "평균 PSNR을 맞췄다"는 뜻으로만 쓴다.\n')
    w('**통제한 것.**\n'
      '- 모든 방법이 같은 블러 이미지(같은 커널, 같은 시드)를 입력으로 받는다. 같은 GT와 같은 탐지기 설정을 쓴다.\n'
      '- 모델 가중치는 바뀌지 않는다. 방법마다 파라미터 해시가 같고, 다른 방법을 모두 돌린 뒤에도 G(x)가 bit 단위로 '
      '같았다(검증 15번).\n'
      '- RQ3의 0·A·B 결과는 새 코드로 100장을 다시 돌려 **완전히 같은 경우에만** 재사용했다(21/21 일치, 검증 11·12번).\n'
      '- 복원 이미지는 저장하지 않았다. 정성 사례만 같은 코드로 다시 만들었고, 다시 만든 이미지의 PSNR이 실험 기록과 '
      '0.01 dB 이내로 같은지 확인했다.\n')


def sec9(w):
    w('## 9. 평가 지표 및 계산 방법\n')
    w('**탐지 지표.**\n'
      '- mAP50-95, mAP50: 표준 COCOeval(YOLO conf 0.001의 전체 예측). 조건마다 공식 값 그대로 쓴다.\n'
      '- Precision, Recall, TP, FP, FN: score ≥ 0.25 예측과 IoU 0.5 매칭 기준.\n'
      '- **주 통계 지표는 recall이다.** mAP는 이미지마다 나눠 평균할 수 없다(데이터셋 전체의 순위로 계산되는 값이라서). '
      '그래서 mAP는 신뢰구간 없이 기술 통계로만 보고한다.\n')
    w('**방향 지표(한 블러 길이 안에서).**\n'
      '- ΔR = R(0°) − R(90°). 양수면 수직 블러가 더 덜 복구된다는 뜻이다. |ΔR|은 그 크기다.\n'
      '- R(45°) − R(135°): 대각선끼리의 대조군이다.\n'
      '- 4방향 recall의 표준편차(ddof = 0), 최대 − 최소, **최악 방향 recall**(4개 중 최솟값), **4방향 평균 recall**(4개 '
      'recall의 산술평균).\n'
      '- 방향별 mAP의 평균과 최솟값: 방향마다 계산한 공식 mAP를 평균한 값이다. 4방향 예측을 합쳐 다시 계산한 '
      '"pooled mAP"가 아니다.\n')
    w('**개선량.**\n'
      '- Gap Improvement(M) = |ΔR_A| − |ΔR_M|. 양수면 표준 복원보다 방향 격차가 줄었다.\n'
      '- ΔRecall = Recall(M) − Recall(A), ΔmAP = mAP(M) − mAP(A). 방향별 값과 평균을 함께 본다.\n'
      '- 단위 pp(퍼센트포인트): 30%에서 32%가 되면 +2 pp다.\n')
    w('**격차가 줄었다고 좋아진 것은 아니다.** 예를 들어 수평 32%, 수직 24%가 둘 다 20%가 되면 격차는 0이 된다. 하지만 '
      '이것은 둘 다 나빠진 것이다. 그래서 각 방법을 다섯 가지로 분류한다(사전 고정, A 대비, 21 px).\n')
    w(table(['분류', '평균 recall 변화(95% CI)', '격차 변화(Gap Improvement의 95% CI)'], [
        ['전체 성능 개선 및 격차 감소', '하한 > 0', '하한 > 0'],
        ['전체 성능 유지 및 격차 감소', '전체가 ±1 pp 안', '하한 > 0'],
        ['성능 손실을 동반한 격차 감소', '상한 < 0', '하한 > 0'],
        ['전체 성능 개선 및 격차 증가', '하한 > 0', '상한 < 0'],
        ['전체 성능 및 방향 균형 모두 악화', '상한 < 0', '상한 < 0'],
    ]) + '\n')
    w('이 다섯 가지에 들지 않는 조합은 "해당 범주 없음"과 함께 실제 판정을 그대로 적는다.\n')
    w('**통계.**\n'
      '- 같은 이미지·같은 GT를 모든 방법에 쓰므로 **짝지은 비교**다.\n'
      '- **이미지 단위 클러스터 부트스트랩**: 이미지를 복원 추출하고(다항 가중치, B = 2000, 시드 0), 뽑힌 이미지의 모든 '
      '객체·방향·방법을 함께 가져간다. 한 이미지 안의 객체들은 서로 독립이 아니기 때문이다.\n'
      '- 같은 가중치 행렬을 모든 비교에 공유한다. 절댓값, 최솟값, 표준편차, 차이는 반복마다 다시 계산한다.\n'
      '- 95% CI는 백분위수 구간이다. p = 2(k+1)/(B+1)(양측)이라 가장 작은 값이 약 0.001이다. 주 검정에는 Holm 보정을 '
      '적용한다.\n'
      '- 효과 크기(pp와 CI)를 먼저 보고, p값은 그다음에 본다.\n')


# ======================================================================================== result tables
A21 = dict(dataset='eval', length=21, population='all')


def tbl_dir(bb, ds='eval', methods=M_ALL, length=21, with_map=True):
    k = dict(dataset=ds, length=length, population='all', backbone=bb)
    rows = []
    for m in methods:
        r = [M_LBL[m]] + [g(DM, method=m, stat=f'R{a}', **k) for a in (0, 45, 90, 135)]
        r += [eci(DM, fmt='{:.1f}', method=m, stat='macro', **k), g(DM, method=m, stat='worst', **k),
              eci(DM, method=m, stat='dR', **k), g(DM, method=m, stat='absdR', **k)]
        if with_map:
            r += [g(DM, method=m, stat='map50_95_mean_per_angle', **k), g(DM, method=m, stat='map50_95_worst', **k),
                  g(DM, method=m, stat='psnr_mean4', fmt='{:.2f}', scale=1, **k)]
        rows.append(r)
    head = ['방법', 'R0°', 'R45°', 'R90°', 'R135°', '4방향 평균 recall [95% CI]', '최악 방향', 'ΔR = R0° − R90° [95% CI]',
            '\\|ΔR\\|']
    if with_map:
        head += ['mAP50-95 방향 평균', 'mAP50-95 최악', 'PSNR 평균 (dB)']
    return table(head, rows)


def tbl_vs(bb, ds='eval', methods=('B', 'C', 'D', 'E', 'F'), length=21):
    k = dict(dataset=ds, length=length, population='all', backbone=bb)
    rows = []
    for m in methods:
        rows.append([M_LBL[m], eci(VS, method=m, stat='dMacro', **k), eci(VS, method=m, stat='gap_improvement', **k),
                     eci(VS, method=m, stat='dWorst', **k), eci(VS, method=m, stat='dR0', **k),
                     eci(VS, method=m, stat='dR90', **k),
                     g(VS, method=m, stat='d_map50_95_mean_per_angle', fmt='{:+.1f}', **k)])
    return table(['방법 (A와 비교)', '평균 recall 변화 [95% CI]', 'Gap Improvement [95% CI]', '최악 방향 recall 변화',
                  '0° recall 변화', '90° recall 변화', 'mAP50-95 방향 평균 변화'], rows)


def tbl_five(ds='eval'):
    rows = []
    for bb in BBS:
        for m in ('B', 'C', 'D', 'E', 'F'):
            try:
                kk = dict(dataset=ds, backbone=bb, method=m)
                rows.append([BB_NAME[bb], M_LBL[m],
                             f'{g(FC, "dMacro", "{:+.1f}", **kk)} [{g(FC, "dMacro_lo", "{:+.1f}", **kk)}, '
                             f'{g(FC, "dMacro_hi", "{:+.1f}", **kk)}] → {txt(FC, "recall_class", **kk)}',
                             f'{g(FC, "gap_improvement", "{:+.1f}", **kk)} [{g(FC, "gi_lo", "{:+.1f}", **kk)}, '
                             f'{g(FC, "gi_hi", "{:+.1f}", **kk)}] → {txt(FC, "gap_class", **kk)}',
                             f'**{txt(FC, "category", **kk)}**'])
            except ValueError:
                continue
    return table(['백본', '방법', '평균 recall 변화 (pp)', '격차 감소량 (pp)', '분류'], rows)


def tbl_primary(family_prefix):
    d = N._df(PT)
    rows = []
    for r in d[d.family.str.startswith(family_prefix)].itertuples():
        kk = dict(family=r.family, test=r.test, backbone=r.backbone)
        rows.append([r.test, BB_NAME[r.backbone], txt(PT, 'statistic', **kk), txt(PT, 'prediction', **kk),
                     eci(PT, **kk), pv(PT, **kk), pv(PT, 'p_holm', **kk), f'**{txt(PT, "verdict", **kk)}**' +
                     (' (보정 전 CI는 0 제외)' if r.uncorrected_ci_excludes_0 and r.p_holm >= 0.05 else '')])
    return table(['검정', '백본', '통계량', '예측', '추정값 (pp) [95% CI]', 'p', 'Holm p', '판정'], rows)


def sec21(w):
    w('## 21. 연구의 한계\n')
    w('- **같은 데이터에서 발견하고 검증했다.** RQ4 질문은 RQ3의 eval1000 결과를 보고 만들었다. 그래서 eval1000 결과는 '
      '후속 탐색적 분석이다. 독립 holdout 791장으로 P1~P4를 다시 검정했다. 하지만 holdout도 같은 COCO val2017에서 '
      '나왔으므로 "다른 데이터 분포"에 대한 일반화는 보장하지 못한다. holdout에서는 21 px와 선명 원본만, 방법은 0, A, C, D, E만 '
      '돌렸다(B, F, 11·31 px, 복합 블러는 없음).\n'
      '- **합성 블러다.** 직선 커널 하나 또는 두 개로 만든 블러다. 실제 카메라 흔들림(곡선 궤적, 깊이에 따른 차이, '
      '노이즈, 압축)은 포함하지 않았다. 복합 블러도 "두 방향을 차례로 적용한 블러"라는 한 가지 모형일 뿐이다.\n'
      '- **복합 블러의 손상 수준은 평균 PSNR로만 맞췄다.** 같은 PSNR이 같은 정보 손실을 뜻하지는 않는다. 보정은 200장의 '
      '평균으로 했으므로, 테스트 이미지 하나하나의 PSNR은 서로 다르다.\n'
      '- **탐지기는 YOLO11n 하나, 복원 모델은 공개 DeblurGAN-v2 두 개뿐이다.** 다른 탐지기나 다른 복원 모델에서도 같은 '
      '결과가 나온다는 보장은 없다.\n'
      '- **회전은 90°만 썼다.** 45° 회전은 보간이 필요해 화질이 손상되므로 제외했다. 0.5:0.5 외의 TTA 가중치, 3회 이상 '
      '반복도 시험하지 않았다(가중치를 결과에 맞춰 고르면 과적합이 되므로 일부러 고정했다).\n'
      '- **원인은 확인하지 않았다.** 방향 민감성이 학습 데이터 때문인지 모델 구조 때문인지 알 수 없다. GAN이 방향별 블러 '
      '성분을 분리해 지운다고 주장하지 않는다.\n'
      '- **생성기의 정규화 방식.** 원본 코드대로 train 모드 정규화를 썼다. 그래서 출력이 이미지 전체의 통계에 의존한다. '
      '0 패딩 크기와 회전 여부에 따라 통계가 조금 달라지는데, 이것도 방법 간 차이의 일부일 수 있다.\n'
      '- **mAP에는 신뢰구간이 없다.** mAP는 데이터셋 단위 순위 지표라 이미지 부트스트랩으로 다시 계산하지 않았다. '
      '통계 판정은 recall로만 했다.\n'
      '- **탐색적 비교는 많다.** 주 검정 10개(+holdout 8개)만 Holm 보정을 했다. 나머지 표의 95% CI는 보정하지 않은 값이므로 '
      '"CI가 0을 벗어났다"는 것을 확정적 발견으로 읽으면 안 된다.\n'
      '- **holdout은 eval1000보다 작다(791장, GT 5,906개).** 그래서 CI가 더 넓다. holdout에서 "판단 보류"가 나온 칸 중 일부는 '
      '효과가 달라서가 아니라 표본이 작아서일 수 있다. 두 경우를 이 자료로 구별할 수는 없다.\n'
      '- **처리 시간은 RTX 4090 한 대, 배치 1에서 잰 값이다.** 다른 GPU나 배치 처리에서는 비율이 달라질 수 있다.\n'
      '- **새로움을 주장하지 않는다.** 회전 TTA와 반복 복원은 일반적인 아이디어이고, 같은 방법이 기존 연구에 있는지 '
      '체계적으로 조사하지 않았다.\n')


def tbl_latency():
    rows = []
    for bb in BBS:
        for m in ('A', 'B', 'C', 'D', 'E', 'F'):
            k = dict(backbone=bb, method=m)
            rows.append([BB_NAME[bb], M_LBL[m], gi(LS, 'n_forward', **k),
                         g(LS, 'gen_ms_mean', '{:.1f}', 1, **k),
                         f"{g(LS, 'pipeline_ms_mean', '{:.1f}', 1, **k)} / {g(LS, 'pipeline_ms_median', '{:.1f}', 1, **k)}"
                         f" / {g(LS, 'pipeline_ms_p95', '{:.1f}', 1, **k)}",
                         g(LS, 'fps_pipeline', '{:.1f}', 1, **k),
                         f"{g(LS, 'e2e_ms_mean', '{:.1f}', 1, **k)} / {g(LS, 'e2e_ms_p95', '{:.1f}', 1, **k)}",
                         g(LS, 'fps_e2e', '{:.1f}', 1, **k), g(LS, 'peak_gen_mib', '{:.0f}', 1, **k),
                         g(LS, 'pipeline_ms_mean_increase_vs_A_pct', '{:+.0f}', 1, **k)])
    return table(['백본', '방법', 'G 호출', '순수 생성기 (ms)', '파이프라인 평균 / 중앙값 / P95 (ms)', 'FPS (복원)',
                  'YOLO 포함 평균 / P95 (ms)', 'FPS (YOLO 포함)', '최대 GPU 메모리 (MiB)', '파이프라인 시간 A 대비 (%)'],
                 rows)


def tbl_cost():
    CB = 'metrics/cost_benefit.csv'
    rows = []
    for bb in BBS:
        for m in ('B', 'C', 'D', 'E', 'F'):
            k = dict(backbone=bb, method=m)
            rows.append([BB_NAME[bb], M_LBL[m], g(CB, 'extra_pipeline_ms_vs_A', '{:+.1f}', 1, **k),
                         g(CB, 'dmap50_95_vs_A', '{:+.2f}', 100, **k), g(CB, 'dmacro_recall_vs_A', '{:+.1f}', 100, **k)])
    return table(['백본', '방법', '추가 시간 (ms/장, A 대비)', 'mAP50-95 방향 평균 변화 (pp)', '평균 recall 변화 (pp)'], rows)


def tbl_transitions(ds='eval'):
    rows = []
    for bb in BBS:
        for pop, pl in (('all', '전체 GT'), ('sharp', '선명 탐지 GT')):
            for p in ('A→C', 'A→D', 'A→E', 'D→E', 'C→E'):
                k = dict(dataset=ds, backbone=bb, pair=p, condition='21px_pooled', population=pop)
                rows.append([BB_NAME[bb], pl, p, gi(TR, 'n', **k),
                             f"{gi(TR, 'kept', **k)} ({g(TR, 'kept_rate', **k)}%)",
                             f"{gi(TR, 'gained', **k)} ({g(TR, 'gained_rate', **k)}%)",
                             f"{gi(TR, 'lost', **k)} ({g(TR, 'lost_rate', **k)}%)",
                             f"{gi(TR, 'failed', **k)} ({g(TR, 'failed_rate', **k)}%)",
                             g(TR, 'net_rate', '{:+.1f}', **k)])
    return table(['백본', '모집단', '비교', '객체×방향 수', '유지 성공 (TP→TP)', '추가 탐지 (FN→TP)', '기존 탐지 손실 (TP→FN)',
                  '지속 실패 (FN→FN)', '순변화 (pp)'], rows)


def tbl_sharp():
    rows = []
    for bb in BBS:
        for m in ('A', 'B', 'C', 'D', 'E', 'F'):
            k = dict(backbone=bb, method=m)
            rows.append([BB_NAME[bb], M_LBL[m],
                         f"{g(SH, 'recall', '{:.1f}', **k)} [{g(SH, 'recall_lo', '{:.1f}', **k)}, {g(SH, 'recall_hi', '{:.1f}', **k)}]",
                         eci(SH, est='d_vs_original_est', lo='d_vs_original_lo', hi='d_vs_original_hi', **k),
                         (eci(SH, est='d_vs_A_est', lo='d_vs_A_lo', hi='d_vs_A_hi', **k) if m != 'A' else '기준'),
                         f"{gi(SH, 'lost_vs_original', **k)} / {gi(SH, 'gained_vs_original', **k)}",
                         f"{gi(SH, 'fp', **k)} ({gi(SH, 'fp_original', **k)})",
                         g(SH, 'map50_95', '{:.1f}', **k), g(SH, 'psnr', '{:.2f}', 1, **k), g(SH, 'ssim', '{:.3f}', 1, **k),
                         g(SH, 'lpips', '{:.3f}', 1, **k)])
    return table(['백본', '방법', 'recall (%) [95% CI]', '원본 대비 (pp)', 'A 대비 (pp)', '원본 탐지 손실 / 새로 탐지 (개)',
                  'FP (원본 FP)', 'mAP50-95 (%)', 'PSNR (dB)', 'SSIM', 'LPIPS'], rows)


def tbl_h6():
    d = N._df(H6F)
    rows = []
    for r in d.itertuples():
        k = dict(condition=r.condition, backbone=r.backbone, method=r.method)
        rows.append([BB_NAME[r.backbone], txt(H6F, 'statistic', **k), eci(H6F, **k), pv(H6F, 'p_holm', **k),
                     f"**{txt(H6F, 'verdict', **k)}**"])
    return table(['백본', '비교 (예측 < 0)', '추정값 (pp) [95% CI]', 'Holm p (12칸 묶음)', '판정'], rows)


def claim(ok, msg):
    """every qualitative word in the text that depends on a result is backed by an assertion on the data"""
    if not ok:
        raise AssertionError('text claim no longer true: ' + msg)


def rv(f, col='est', **k):
    return float(raw(f, q(**k), col))


def D21(bb, m, stat, fmt='{:.1f}', scale=100, ds='eval'):
    return g(DM, fmt=fmt, scale=scale, dataset=ds, length=21, population='all', backbone=bb, method=m, stat=stat)


def D21v(bb, m, stat, ds='eval'):
    return rv(DM, dataset=ds, length=21, population='all', backbone=bb, method=m, stat=stat)


def V21(bb, m, stat, fmt='{:+.1f}', ds='eval', ci=False):
    k = dict(dataset=ds, length=21, population='all', backbone=bb, method=m, stat=stat)
    return eci(VS, fmt=fmt, **k) if ci else g(VS, fmt=fmt, **k)


def V21v(bb, m, stat, col='est', ds='eval'):
    return rv(VS, col, dataset=ds, length=21, population='all', backbone=bb, method=m, stat=stat)


def TRk(bb, pair, pop='all'):
    return dict(dataset='eval', backbone=bb, pair=pair, condition='21px_pooled', population=pop)


def sec10(w, have_len):
    w('## 10. 단일 방향 블러 실험 결과 (Exp1)\n')
    w('### 10-1. 21 px: 방법별·방향별 recall\n')
    w('표 읽는 법: R0°는 수평(0°) 블러를 넣은 1,000장에서 GT 7,574개 중 탐지된 비율(%)이다. "4방향 평균"은 네 방향 '
      'recall의 평균, "최악 방향"은 넷 중 가장 낮은 값이다. ΔR이 양수면 수직 블러가 수평 블러보다 덜 복구됐다는 뜻이다. '
      'mAP50-95는 방향별 공식 COCO mAP(%)의 평균과 최솟값이고, PSNR은 4방향 평균이다. 그림 2~5가 같은 값을 보여 준다.\n')
    for bb in BBS:
        w(f'**{BB_NAME[bb]}**\n')
        w(tbl_dir(bb) + '\n')
    for bb in BBS:
        claim(D21v(bb, 'A', 'dR') > 0 and D21v(bb, 'B', 'dR') < 0 and D21v(bb, 'F', 'dR') < 0
              and D21v(bb, 'E', 'dR') > 0 and D21v(bb, 'D', 'dR') > 0, 'sign pattern A/D/E > 0, B/F < 0')
        claim(D21v(bb, 'C', 'absdR') < 0.25 * D21v(bb, 'A', 'absdR'), 'C gap much smaller than A')
    w('**결과 해석(쉬운 설명)**\n')
    w(f'- **블러만(0)**: 어느 방향이든 recall이 {D21("mob", "0", "R90")}~{D21("mob", "0", "R45")}%로 낮고, 방향 차이는 '
      f'작다(ΔR {D21("mob", "0", "dR", "{:+.1f}")} pp). 블러 자체는 방향에 따라 피해가 크게 다르지 않다.\n'
      f'- **표준 복원(A)**: 복원하면 recall이 크게 오른다. 하지만 수평 블러가 수직 블러보다 훨씬 잘 복구된다. ΔR은 '
      f'MobileNet {D21("mob", "A", "dR", "{:+.1f}")} pp, Inception {D21("inc", "A", "dR", "{:+.1f}")} pp다(RQ3의 발견).\n'
      f'- **90° 회전 복원(B)**: 부호가 뒤집힌다(MobileNet {D21("mob", "B", "dR", "{:+.1f}")}, Inception '
      f'{D21("inc", "B", "dR", "{:+.1f}")} pp). 이번에는 수직 블러가 더 잘 복구된다.\n'
      f'- **회전 TTA(C)**: 두 결과를 평균하니 격차 \\|ΔR\\|이 MobileNet {D21("mob", "A", "absdR")} → '
      f'{D21("mob", "C", "absdR")} pp, Inception {D21("inc", "A", "absdR")} → {D21("inc", "C", "absdR")} pp로 크게 '
      f'줄었다. 4방향 평균 recall은 A와 거의 같다(MobileNet {D21("mob", "A", "macro")} → {D21("mob", "C", "macro")}%, '
      f'Inception {D21("inc", "A", "macro")} → {D21("inc", "C", "macro")}%).\n'
      f'- **두 번 표준 복원(D)과 회전 순차 복원(E)**: 4방향 평균 recall이 A보다 약간 높다(MobileNet D '
      f'{D21("mob", "D", "macro")}, E {D21("mob", "E", "macro")}% vs A {D21("mob", "A", "macro")}%). 방향 모양은 A와 거의 '
      f'같다(ΔR: D {D21("mob", "D", "dR", "{:+.1f}")}, E {D21("mob", "E", "dR", "{:+.1f}")} pp, MobileNet).\n'
      f'- **역순 회전 순차 복원(F)**: 방향 모양이 B와 비슷하다(ΔR MobileNet {D21("mob", "F", "dR", "{:+.1f}")}, Inception '
      f'{D21("inc", "F", "dR", "{:+.1f}")} pp). 평균 recall은 A보다 낮다.\n')
    w('💡 **새로 알게 된 점: 방향 편향은 "첫 번째 복원"의 방향이 거의 정한다.** E는 마지막 복원을 회전해서 했는데도 방향 '
      'ΔR이 A와 비슷하다. 반대로 F는 마지막 복원을 원래 방향으로 했는데도 B와 비슷하다. 두 번째 복원은 첫 번째 복원이 '
      '만든 결과를 조금만 바꾼다는 뜻이다. 처음 기대(2차 복원이 남은 수직 성분을 지워 줄 것)와 달리, 2차 복원으로는 '
      '1차에서 생긴 방향 격차가 거의 메워지지 않았다. 이것은 탐지 결과에서 본 현상이고, 생성기 내부에서 무슨 일이 일어나는지는 '
      '이 실험으로 알 수 없다.\n')
    claim(D21v('mob', 'C', 'psnr_mean4') > D21v('mob', 'A', 'psnr_mean4') > D21v('mob', 'E', 'psnr_mean4'),
          'PSNR C > A > E (mob)')
    w(f'- **화질(PSNR)과 탐지의 방향이 다르다.** 두 번 복원한 D·E·F는 A보다 PSNR이 낮다(MobileNet A '
      f'{D21("mob", "A", "psnr_mean4", "{:.2f}", 1)} dB, E {D21("mob", "E", "psnr_mean4", "{:.2f}", 1)} dB). 그런데 '
      f'평균 recall은 D·E가 오히려 조금 높다. TTA(C)는 평균을 내기 때문에 PSNR이 가장 높다'
      f'({D21("mob", "C", "psnr_mean4", "{:.2f}", 1)} dB). 하지만 평균 recall은 A와 비슷하다. 16절(H7)에서 자세히 본다.\n')
    w('### 10-2. 표준 복원(A)과의 차이 (21 px, 95% CI)\n')
    w('A와 비교한 변화량이다. 모두 같은 이미지·같은 GT에서 짝지어 계산했다. "Gap Improvement"가 양수면 A보다 방향 격차가 '
      '줄었다는 뜻이다.\n')
    for bb in BBS:
        w(f'**{BB_NAME[bb]}**\n')
        w(tbl_vs(bb) + '\n')
    for bb in BBS:
        claim(V21v(bb, 'E', 'dMacro', 'lo') > 0 and V21v(bb, 'D', 'dMacro', 'lo') > 0, 'D, E macro > A (CI above 0)')
        claim(V21v(bb, 'C', 'dR0') < 0 < V21v(bb, 'C', 'dR90'), 'C: 0 deg down, 90 deg up')
        claim(abs(V21v(bb, 'E', 'dMacro')) < 0.01 and abs(V21v(bb, 'D', 'dMacro')) < 0.01, 'D, E change < 1 pp')
    w('**결과 해석**\n')
    w(f'- TTA(C)의 격차 감소는 **잘 되던 방향을 조금 내주고 약한 방향을 끌어올린 결과**다. MobileNet에서 90° recall은 '
      f'{V21("mob", "C", "dR90")} pp 올랐지만 0° recall은 {V21("mob", "C", "dR0")} pp 내려갔다(Inception: '
      f'{V21("inc", "C", "dR90")}, {V21("inc", "C", "dR0")} pp). 그래서 평균은 거의 그대로이고 최악 방향은 좋아졌다.\n'
      f'- D와 E의 평균 recall 증가는 1 pp보다 훨씬 작다(MobileNet D {V21("mob", "D", "dMacro")}, E '
      f'{V21("mob", "E", "dMacro")} pp). 통계적으로는 0보다 크다(CI 하한이 0보다 큼). 하지만 개수로 바꾸면 4방향을 합친 '
      f'{gi(TR, "n", **TRk("mob", "A→E"))}개(물체 × 방향) 중 순증가 {gi(TR, "net", **TRk("mob", "A→E"))}개다(13절).\n'
      f'- B와 F는 평균 recall이 A보다 낮다. 0° recall을 크게 잃기 때문이다(MobileNet B {V21("mob", "B", "dR0")}, '
      f'F {V21("mob", "F", "dR0")} pp).\n')
    if have_len:
        w('### 10-3. 블러 길이(11·21·31 px)에 따른 변화\n')
        w('4방향 평균 recall(%)과 격차 \\|ΔR\\|(pp)을 길이별로 비교한다(그림 6). 95% CI는 '
          '`metrics/direction_metrics.csv`에 있다.\n')
        for bb in BBS:
            rows = []
            for m in M_ALL:
                r = [M_LBL[m]]
                for L in (11, 21, 31):
                    k = dict(dataset='eval', length=L, population='all', backbone=bb, method=m)
                    r += [g(DM, stat='macro', **k), g(DM, stat='absdR', **k)]
                rows.append(r)
            w(f'**{BB_NAME[bb]}**\n')
            w(table(['방법', '11 px 평균', '11 px \\|ΔR\\|', '21 px 평균', '21 px \\|ΔR\\|', '31 px 평균', '31 px \\|ΔR\\|'],
                    rows) + '\n')
        interp_len(w)


def DLv(bb, m, stat, L):
    return rv(DM, dataset='eval', length=L, population='all', backbone=bb, method=m, stat=stat)


def VLv(bb, m, stat, L, col='est'):
    return rv(VS, col, dataset='eval', length=L, population='all', backbone=bb, method=m, stat=stat)


def DL(bb, m, stat, L, fmt='{:.1f}'):
    return g(DM, fmt=fmt, dataset='eval', length=L, population='all', backbone=bb, method=m, stat=stat)


def VL(bb, m, stat, L, fmt='{:+.1f}', ci=False):
    k = dict(dataset='eval', length=L, population='all', backbone=bb, method=m, stat=stat)
    return eci(VS, fmt=fmt, **k) if ci else g(VS, fmt=fmt, **k)


def interp_len(w):
    LS3 = (11, 21, 31)
    for bb in BBS:
        claim(DLv(bb, 'A', 'absdR', 11) < min(DLv(bb, 'A', 'absdR', 21), DLv(bb, 'A', 'absdR', 31)), 'A gap smallest at 11 px')
        claim(max(DLv(bb, 'C', 'absdR', L) for L in LS3) < 0.015, 'C gap < 1.5 pp at every length')
        claim(all(DLv(bb, 'C', 'absdR', L) < 0.35 * DLv(bb, 'A', 'absdR', L) for L in LS3), 'C gap << A gap at every length')
        claim(all(VLv(bb, 'C', 'gap_improvement', L, 'lo') > 0 and VLv(bb, 'C', 'dWorst', L, 'lo') > 0 for L in LS3),
              'C gap and worst improve at every length')
        claim(max(abs(VLv(bb, 'C', 'dMacro', L)) for L in LS3) < 0.003, 'C macro change < 0.3 pp at every length')
        claim(VLv(bb, 'C', 'gap_improvement', 11) < min(VLv(bb, 'C', 'gap_improvement', L) for L in (21, 31)),
              'C gap reduction smallest at 11 px')
        claim(VLv(bb, 'E', 'dMacro', 31) > VLv(bb, 'E', 'dMacro', 11) and
              VLv(bb, 'E', 'gap_improvement', 11) < VLv(bb, 'E', 'gap_improvement', 21) < VLv(bb, 'E', 'gap_improvement', 31),
              'E gain grows with length')
        claim(all(VLv(bb, 'E', 'gap_improvement', L) > VLv(bb, 'D', 'gap_improvement', L) for L in LS3), 'E gap better than D')
        claim(VLv(bb, 'B', 'dMacro', 11) > VLv(bb, 'B', 'dMacro', 21) > VLv(bb, 'B', 'dMacro', 31), 'B loss grows with length')
        claim(all(VLv(bb, 'E', 'dMacro', L, 'hi') < 0.01 for L in LS3), 'E gain < 1 pp at every length')
    claim(DLv('inc', 'A', 'absdR', 11) < DLv('inc', 'A', 'absdR', 21) < DLv('inc', 'A', 'absdR', 31), 'inc A gap monotone')
    claim(abs(DLv('mob', 'A', 'absdR', 21) - DLv('mob', 'A', 'absdR', 31)) < 0.002, 'mob A gap 21 ~ 31')
    claim(VLv('inc', 'C', 'dMacro', 31, 'hi') < 0 and all(VLv('inc', 'C', 'dMacro', L, 'hi') > 0 for L in (11, 21)) and
          all(VLv('mob', 'C', 'dMacro', L, 'lo') < 0 < VLv('mob', 'C', 'dMacro', L, 'hi') for L in LS3),
          'C macro: only inc 31 px CI below 0')
    claim(VLv('mob', 'E', 'dMacro', 11, 'lo') < 0 < VLv('mob', 'E', 'dMacro', 11, 'hi') and
          all(VLv('mob', 'E', 'dMacro', L, 'lo') > 0 for L in (21, 31)) and
          all(VLv('inc', 'E', 'dMacro', L, 'lo') > 0 for L in LS3), 'E macro CI pattern over lengths')
    w('**결과 해석**\n')
    w(f'- **A의 방향 격차는 블러가 짧을 때 가장 작다.** \\|ΔR\\|이 MobileNet {DL("mob", "A", "absdR", 11)} → '
      f'{DL("mob", "A", "absdR", 21)} → {DL("mob", "A", "absdR", 31)} pp, Inception {DL("inc", "A", "absdR", 11)} → '
      f'{DL("inc", "A", "absdR", 21)} → {DL("inc", "A", "absdR", 31)} pp다. Inception은 길이가 늘수록 커졌고, MobileNet은 '
      '21 px와 31 px가 비슷했다. 길이가 바뀌어도 방향 편향(수평 > 수직)의 부호는 그대로였다.\n'
      f'- **TTA(C)는 세 길이 모두에서 격차를 1.5 pp 아래로 줄였다**(MobileNet {DL("mob", "C", "absdR", 11)} / '
      f'{DL("mob", "C", "absdR", 21)} / {DL("mob", "C", "absdR", 31)} pp, Inception {DL("inc", "C", "absdR", 11)} / '
      f'{DL("inc", "C", "absdR", 21)} / {DL("inc", "C", "absdR", 31)} pp). 최악 방향 recall도 세 길이 모두 A보다 높았다'
      f'(MobileNet {VL("mob", "C", "dWorst", 11)} / {VL("mob", "C", "dWorst", 21)} / {VL("mob", "C", "dWorst", 31)} pp). '
      'A의 격차가 가장 작은 11 px에서는 줄어든 양도 가장 작았다.\n'
      f'- **TTA의 평균 recall 변화는 세 길이 모두 ±0.3 pp 안이었다.** 다만 Inception 31 px에서는 '
      f'{VL("inc", "C", "dMacro", 31, "{:+.2f}", ci=True)} pp로 CI가 0보다 작았다. 작지만 "손해가 없다"고 말할 수는 없는 '
      '결과다. 나머지 다섯 칸은 CI가 0을 포함했다.\n'
      f'- **E의 작은 이득은 블러가 길수록 커졌다.** 평균 recall 변화가 MobileNet {VL("mob", "E", "dMacro", 11, "{:+.2f}")} → '
      f'{VL("mob", "E", "dMacro", 21, "{:+.2f}")} → {VL("mob", "E", "dMacro", 31, "{:+.2f}")} pp, Inception '
      f'{VL("inc", "E", "dMacro", 11, "{:+.2f}")} → {VL("inc", "E", "dMacro", 21, "{:+.2f}")} → '
      f'{VL("inc", "E", "dMacro", 31, "{:+.2f}")} pp다. MobileNet 11 px에서는 CI가 0을 포함했다. 모든 길이에서 1 pp보다 '
      f'작다. 격차 감소도 MobileNet {VL("mob", "E", "gap_improvement", 11, "{:+.2f}")} → '
      f'{VL("mob", "E", "gap_improvement", 21, "{:+.2f}")} → {VL("mob", "E", "gap_improvement", 31, "{:+.2f}")} pp로 '
      '길이와 함께 커졌지만, TTA보다 훨씬 작다.\n'
      f'- E의 격차 감소는 세 길이 모두 D보다 컸다(31 px MobileNet: E {VL("mob", "E", "gap_improvement", 31, "{:+.2f}")}, '
      f'D {VL("mob", "D", "gap_improvement", 31, "{:+.2f}")} pp). 회전의 몫이 방향 격차에서만 조금 보인다는 10-1절의 관찰과 '
      '같은 방향이다. 이 비교는 사전 검정 대상이 아니다.\n'
      f'- **회전 복원(B)의 평균 손실은 블러가 길수록 커졌다**(MobileNet {VL("mob", "B", "dMacro", 11, "{:+.2f}")} → '
      f'{VL("mob", "B", "dMacro", 21, "{:+.2f}")} → {VL("mob", "B", "dMacro", 31, "{:+.2f}")} pp, Inception '
      f'{VL("inc", "B", "dMacro", 11, "{:+.2f}")} → {VL("inc", "B", "dMacro", 21, "{:+.2f}")} → '
      f'{VL("inc", "B", "dMacro", 31, "{:+.2f}")} pp). 회전 한 번만으로는 A를 대신할 수 없다.\n')


def sec14(w, have_hold):
    w('## 14. 방향별 편향 완화 분석\n')
    w('격차가 줄어든 것과 성능이 좋아진 것은 다르다(9절). 그래서 평균 recall 변화와 격차 변화를 함께 보고, 사전에 정한 '
      '다섯 가지로 분류했다. 기준은 표준 복원 A이고 21 px, 전체 GT, 95% CI다.\n')
    w('**eval1000**\n')
    w(tbl_five('eval') + '\n')
    for bb in BBS:
        claim(txt(FC, 'category', dataset='eval', backbone=bb, method='C').startswith('전체 성능 유지 및 격차 감소'),
              'C = 유지 + 감소')
    w('**해석**\n')
    w(f'- **TTA(C)는 두 백본 모두 "전체 성능 유지 및 격차 감소"다.** 평균 recall 변화의 95% CI가 ±1 pp 안에 있으므로 '
      f'"유지"라고 부를 수 있다. 격차는 MobileNet에서 {V21("mob", "C", "gap_improvement", ci=True)} pp, Inception에서 '
      f'{V21("inc", "C", "gap_improvement", ci=True)} pp 줄었다.\n'
      f'- 다만 격차가 줄어든 방식은 "약한 방향만 올라감"이 아니다. **잘 되던 0°를 내주고 90°를 올린 것**이다(10-2절). '
      f'그래서 최악 방향 recall은 좋아졌지만(MobileNet {V21("mob", "C", "dWorst", ci=True)}, Inception '
      f'{V21("inc", "C", "dWorst", ci=True)} pp), 0° 블러만 있는 상황이라면 TTA가 A보다 손해다.\n'
      f'- **회전 순차 복원(E)** 은 두 백본 모두 분류상 "{txt(FC, "category", dataset="eval", backbone="mob", method="E")}"다. '
      f'하지만 크기가 작다. 평균 recall {V21("mob", "E", "dMacro", ci=True)} pp, 격차 감소 '
      f'{V21("mob", "E", "gap_improvement", ci=True)} pp로, 격차의 대부분(MobileNet {D21("mob", "E", "absdR")} pp)이 '
      f'그대로 남는다.\n'
      f'- **D, B, F**는 다섯 범주에 들지 않는다. D는 평균은 조금 오르지만 격차 변화가 불분명하다. B와 F는 평균이 '
      f'떨어지고 격차의 크기는 A와 비슷하다(부호만 바뀜).\n')
    claim(V21v('mob', 'C', 'dWorst') > V21v('mob', 'E', 'dWorst') and V21v('inc', 'C', 'dWorst') > V21v('inc', 'E', 'dWorst'),
          'C worst gain > E worst gain')
    claim(raw(FC, q(dataset='eval', backbone='inc', method='E'), 'category') ==
          raw(FC, q(dataset='eval', backbone='mob', method='E'), 'category'), 'E same category for both backbones')
    shp = lambda bb, m, pop='sharp': rv(DM, dataset='eval', length=21, population=pop, backbone=bb, method=m, stat='absdR')
    for bb in BBS:  # same pattern: C removes most of the gap, E keeps about the same share of it as in all GT
        claim(shp(bb, 'C') < 0.5 * shp(bb, 'A') and
              abs(shp(bb, 'E') / shp(bb, 'A') - shp(bb, 'E', 'all') / shp(bb, 'A', 'all')) < 0.1, 'sharp population pattern')
        claim(1.6 < shp(bb, 'A') / shp(bb, 'A', 'all') < 2.0, 'sharp population gap is close to twice the all-GT gap')
    sp = lambda bb, m: g(DM, dataset="eval", length=21, population="sharp", backbone=bb, method=m, stat="absdR")
    w('**선명 원본에서 탐지된 GT만 볼 때(보조 모집단).** "블러가 없었으면 찾았을 물체"만 대상으로 하면 격차가 전체 GT보다 '
      '두 배 가까이 커진다. 하지만 방법 사이의 양상은 같다. TTA는 격차의 대부분을 없애고, E는 전체 GT에서와 비슷한 비율만 '
      f'줄인다. \\|ΔR\\|은 MobileNet A {sp("mob", "A")}, C {sp("mob", "C")}, E {sp("mob", "E")} pp, Inception '
      f'A {sp("inc", "A")}, C {sp("inc", "C")}, E {sp("inc", "E")} pp다.\n')
    if have_hold:
        w('**독립 holdout(791장)에서 같은 분류**\n')
        w(tbl_five('holdout') + '\n')
        H = dict(dataset='holdout')
        cat = lambda bb, m: raw(FC, q(dataset='holdout', backbone=bb, method=m), 'category')
        claim(cat('mob', 'C').startswith('전체 성능 개선 및 격차 감소') and cat('mob', 'E').startswith('전체 성능 개선 및 격차 감소')
              and cat('inc', 'C').startswith('해당 범주 없음') and cat('inc', 'E').startswith('전체 성능 유지 및 격차 감소'),
              'holdout five-category pattern')
        hd = lambda bb, m, st, fmt='{:+.1f}': g(DM, fmt=fmt, dataset='holdout', length=21, population='all', backbone=bb,
                                                 method=m, stat=st)
        claim(rv(DM, 'hi', dataset='holdout', length=21, population='all', backbone='inc', method='C', stat='dR') > 0 >
              rv(DM, dataset='holdout', length=21, population='all', backbone='inc', method='C', stat='dR'), 'inc C dR < 0, CI incl 0')
        w('**holdout 해석**\n')
        w(f'- **MobileNet은 eval1000과 같은 결론이 다시 나왔다.** TTA(C)는 격차를 크게 줄였고(\\|ΔR\\| {hd("mob", "A", "absdR", "{:.1f}")} → '
          f'{hd("mob", "C", "absdR", "{:.1f}")} pp), holdout에서는 평균 recall 변화의 CI 하한도 0보다 커서 "전체 성능 개선 및 격차 '
          f'감소"로 분류됐다(평균 recall {g(FC, "dMacro", "{:+.1f}", **H, backbone="mob", method="C")} pp). E도 eval1000과 같은 '
          f'범주다.\n'
          f'- **Inception은 결과가 달랐다.** holdout에서는 표준 복원(A)의 격차 자체가 작았다(ΔR {hd("inc", "A", "dR")} pp, '
          f'eval1000에서는 {D21("inc", "A", "dR", "{:+.1f}")} pp). 그리고 TTA가 격차를 반대쪽으로 살짝 넘겼다(ΔR '
          f'{hd("inc", "C", "dR")} pp, 95% CI {eci(DM, dataset="holdout", length=21, population="all", backbone="inc", method="C", stat="dR")}). '
          '그래서 격차의 크기 \\|ΔR\\|이 줄었는지는 판단할 수 없다. 0.5:0.5 평균은 원래 방향(A)과 회전 방향(B)의 치우침이 같은 '
          '크기로 반대일 때 정확히 상쇄된다. 두 치우침의 크기가 다르면 한쪽으로 넘칠 수 있다.\n'
          f'- E는 Inception holdout에서 "{cat("inc", "E")}"이다. 평균 recall 이득은 이번에도 작다'
          f'({g(FC, "dMacro", "{:+.1f}", **H, backbone="inc", method="E")} pp).\n')


AR_KO = {'EV': '극세로형 EV (AR≤0.5)', 'V': '세로형 V (0.5–0.8)', 'S': '정사각형 S (0.8–1.25)', 'H': '가로형 H (1.25–2)',
         'EH': '극가로형 EH (AR≥2)'}


def G21(bb, m, group, stat, fmt='{:+.1f}'):
    return g(GD, fmt=fmt, backbone=bb, method=m, group=group, stat=stat)


def G21v(bb, m, group, stat):
    return rv(GD, backbone=bb, method=m, group=group, stat=stat)


def sec12(w):
    w('## 12. 객체 형태별 분석\n')
    w('RQ3의 종횡비(AR = 박스 너비 / 높이) 다섯 그룹을 그대로 썼다. 21 px, 전체 GT다. 아래 표의 값은 그룹 안에서 계산한 '
      'ΔR = R0° − R90°(pp)이다(95% CI는 `metrics/group_direction.csv`). 그림 7은 같은 값을 열지도로 보여 준다(부호 있는 '
      'ΔR과 절댓값 \\|ΔR\\|을 따로 그림).\n')
    for bb in BBS:
        rows = []
        for a in ('EV', 'V', 'S', 'H', 'EH'):
            grp = f'ar:{a}'
            rows.append([AR_KO[a], gi(GD, 'n_obj', backbone=bb, method='A', group=grp, stat='dR')] +
                        [G21(bb, m, grp, 'dR') for m in M_ALL])
        w(f'**{BB_NAME[bb]}: 그룹별 ΔR (pp)**\n')
        w(table(['형태 그룹', '객체 수'] + [M_LBL[m] for m in M_ALL], rows) + '\n')
    w('**형태 상호작용 I = ΔR(가로형 H+EH) − ΔR(세로형 EV+V)** (RQ3의 지표). 전체 격차 ΔR과는 다른 양이다. ΔR은 "모든 물체가 '
      '함께 겪는 방향 차이"이고, I는 "가로로 긴 물체와 세로로 긴 물체가 서로 다른 방향에 약한 정도"다.\n')
    for bb in BBS:
        rows = []
        for m in M_ALL:
            r = [M_LBL[m], eci(IA, backbone=bb, method=m, stat='I'), eci(IA, backbone=bb, method=m, stat='dR_H+EH'),
                 eci(IA, backbone=bb, method=m, stat='dR_EV+V')]
            r.append(eci(IA, backbone=bb, method=m, stat='I_minus_I_A') if m != 'A' else '기준')
            rows.append(r)
        w(f'**{BB_NAME[bb]}**\n')
        w(table(['방법', 'I [95% CI]', '가로형 ΔR', '세로형 ΔR', 'I − I(A)'], rows) + '\n')
    for bb in BBS:
        for m in ('B', 'C', 'D', 'E', 'F'):
            claim(rv(IA, 'lo', backbone=bb, method=m, stat='I_minus_I_A') < 0 < rv(IA, 'hi', backbone=bb, method=m,
                                                                                     stat='I_minus_I_A'),
                  f'I − I_A CI includes 0 ({bb} {m})')
        claim(G21v(bb, 'A', 'ar:S', 'dR') > 0.03, 'square objects still biased under A')
    w('**요청서의 다섯 질문에 대한 답**\n')
    w(f'1. *TTA를 쓰면 전체 방향 편향이 줄어드는가?* 그렇다. 21 px 전체 \\|ΔR\\|이 MobileNet {D21("mob", "A", "absdR")} → '
      f'{D21("mob", "C", "absdR")} pp, Inception {D21("inc", "A", "absdR")} → {D21("inc", "C", "absdR")} pp로 줄었다(14절).\n'
      f'2. *형태별 취약성 차이(I)도 함께 줄어드는가?* **아니다.** 어떤 방법에서도 I − I(A)의 95% CI가 0을 포함한다. 예를 '
      f'들어 MobileNet의 I는 A {g(IA, fmt="{:+.1f}", backbone="mob", method="A", stat="I")}, C '
      f'{g(IA, fmt="{:+.1f}", backbone="mob", method="C", stat="I")} pp다. TTA는 **모든 물체가 함께 겪는 방향 차이**(복원 '
      f'모델의 치우침)를 상쇄한다. 하지만 **물체 모양에 따른 차이**는 그대로 남는다. 블러가 물체의 짧은 축을 따라 번지면 '
      f'더 해롭다는 RQ3의 물리적 효과는 추론 방법으로 지워지지 않는다고 해석할 수 있다.\n'
      f'3. *순차 복원이 가로형이나 세로형 중 특정 형태에 더 유리한가?* 뚜렷하지 않다. E의 그룹별 평균 recall 변화(A 대비)는 '
      f'MobileNet에서 {G21("mob", "E", "ar:H", "dMacro")}(H) ~ {G21("mob", "E", "ar:S", "dMacro")}(S) pp로 모두 작다.\n'
      f'4. *정사각형에 가까운 물체에서도 방향 편향이 보이는가?* 그렇다. 정사각형 그룹에서도 A의 ΔR은 MobileNet '
      f'{G21("mob", "A", "ar:S", "dR")}, Inception {G21("inc", "A", "ar:S", "dR")} pp다. 모양이 원인이라면 정사각형에서는 '
      f'차이가 작아야 한다. 따라서 이 격차는 물체 모양보다 **복원 모델 쪽의 방향 치우침**에서 나온다고 보는 것이 자연스럽다. '
      f'TTA를 쓰면 정사각형 그룹의 ΔR이 {G21("mob", "C", "ar:S", "dR")} pp(MobileNet)로 줄어든다.\n'
      f'5. *작은 물체일수록 반복 복원의 부작용이 심한가?* 21 px에서는 그런 경향이 보이지 않는다. A 대비 평균 recall 변화는 '
      f'small 물체에서 D {G21("mob", "D", "size:small", "dMacro", "{:+.2f}")}, E '
      f'{G21("mob", "E", "size:small", "dMacro", "{:+.2f}")} pp(MobileNet)로 오히려 0보다 조금 크다. 선명 원본에서의 크기별 '
      f'결과는 15절에 있다.\n')


def sec13(w):
    w('## 13. 객체 단위 탐지 성공 및 실패 변화\n')
    w('같은 GT 물체가 두 방법에서 각각 탐지됐는지를 짝지어 센다. 21 px 4방향을 합친 (물체 × 방향) 단위다(eval1000 기준 '
      '7,574 × 4). "선명 탐지 GT"는 블러가 없을 때 YOLO가 찾았던 물체만 센 것이다. 그림 11이 같은 값을 보여 준다.\n')
    w(tbl_transitions() + '\n')
    k = dict(dataset='eval', condition='21px_pooled', population='all')
    claim(rv(TR, 'gained', backbone='mob', pair='D→E', **k) > 100 and abs(rv(TR, 'net_rate', backbone='mob', pair='D→E', **k))
          < 0.001, 'D->E many changes, net ~ 0')
    w('**해석**\n')
    w(f'- 평균 recall 차이가 작아도 **물체 단위로는 많이 바뀐다.** MobileNet A→C에서 새로 찾은 경우가 '
      f'{gi(TR, "gained", backbone="mob", pair="A→C", **k)}개, 잃은 경우가 {gi(TR, "lost", backbone="mob", pair="A→C", **k)}개다. '
      f'둘이 거의 상쇄되어 순변화가 {g(TR, "net_rate", "{:+.1f}", backbone="mob", pair="A→C", **k)} pp에 그친다. TTA는 '
      f'"모두에게 조금씩 좋은" 방법이 아니라, 어떤 물체는 살리고 어떤 물체는 놓치는 재분배에 가깝다.\n'
      f'- A→E(MobileNet)는 추가 {gi(TR, "gained", backbone="mob", pair="A→E", **k)}개, 손실 '
      f'{gi(TR, "lost", backbone="mob", pair="A→E", **k)}개로 순변화 {g(TR, "net_rate", "{:+.1f}", backbone="mob", pair="A→E", **k)} pp다. '
      f'A→D(추가 {gi(TR, "gained", backbone="mob", pair="A→D", **k)}, 손실 {gi(TR, "lost", backbone="mob", pair="A→D", **k)})와 '
      f'거의 같다.\n'
      f'- **D→E**: 회전을 넣느냐 마느냐만 다른 비교다. 바뀌는 물체는 {gi(TR, "gained", backbone="mob", pair="D→E", **k)} + '
      f'{gi(TR, "lost", backbone="mob", pair="D→E", **k)}개로 적지 않다. 하지만 추가와 손실이 거의 같아서 순변화는 '
      f'{g(TR, "net_rate", "{:+.1f}", backbone="mob", pair="D→E", **k)} pp다(Inception '
      f'{g(TR, "net_rate", "{:+.1f}", backbone="inc", pair="D→E", **k)} pp). 회전은 어떤 물체를 찾을지를 바꾸지만, 평균적으로 더 '
      f'많이 찾게 하지는 않았다.\n'
      f'- 선명 탐지 GT만 보면 "기존 탐지 손실"의 의미가 더 분명해진다. 블러가 없으면 찾을 수 있던 물체를 A는 찾았는데 E가 '
      f'놓친 경우가 MobileNet에서 {gi(TR, "lost", backbone="mob", pair="A→E", dataset="eval", condition="21px_pooled", population="sharp")}'
      f'개다(같은 모집단에서 E가 새로 찾은 경우 '
      f'{gi(TR, "gained", backbone="mob", pair="A→E", dataset="eval", condition="21px_pooled", population="sharp")}개).\n')


def sec18(w):
    w('## 18. 통계 검정 결과\n')
    w('**eval1000 주 검정**(21 px, 사전 고정, 10개를 한 묶음으로 Holm 보정). 추정값은 pp다. p는 부트스트랩 양측 p이고, '
      'B = 2000이라 가장 작은 값이 약 0.001이다("< 0.001"로 표시).\n')
    w(tbl_primary('eval1000') + '\n')
    if (N._df(PT).family.str.startswith('holdout')).any():
        w('**독립 holdout 반복 검정**(791장, 같은 정의, 8개를 한 묶음으로 Holm 보정)\n')
        w(tbl_primary('holdout') + '\n')
        HK = 'holdout 반복 검정 (Holm 8개)'
        vh = lambda t, bb: raw(PT, q(family=HK, test=t, backbone=bb), 'verdict')
        claim(vh('P1', 'mob') == '일치' and vh('P4', 'mob') == 'C 우위' and vh('P2', 'mob') == '판단 보류' and
              vh('P1', 'inc') == '판단 보류' and vh('P2', 'inc') == '판단 보류' and vh('P3', 'mob') == '판단 보류' and
              vh('P3', 'inc') == '판단 보류', 'holdout verdict pattern')
        claim(raw(PT, q(family=HK, test='P2', backbone='mob'), 'lo') > 0, 'holdout P2 mob uncorrected CI > 0')
        w('**holdout에서 다시 확인된 것과 확인되지 않은 것**\n'
          f'- 다시 확인됨: MobileNet의 TTA 격차 감소(P1, {eci(PT, family=HK, test="P1", backbone="mob")} pp)와 최악 방향에서 '
          f'TTA가 E보다 낫다는 결과(P4, {eci(PT, family=HK, test="P4", backbone="mob")} pp).\n'
          f'- 확인되지 않음: E가 A보다 평균 recall이 높다는 결과(P2). MobileNet 추정값 '
          f'{eci(PT, fmt="{:+.2f}", family=HK, test="P2", backbone="mob")} pp는 eval1000'
          f'({eci(PT, fmt="{:+.2f}", family="eval1000 주 검정 (Holm 10개)", test="P2", backbone="mob")} pp)과 비슷하고 보정 전 '
          f'CI도 0을 벗어난다. 하지만 Holm 보정 후 p = {pv(PT, "p_holm", family=HK, test="P2", backbone="mob")}이라 사전 규칙상 '
          '"판단 보류"다. 효과가 아주 작아서 791장으로는 확정하기에 표본이 부족했다고 볼 수 있다.\n'
          f'- 확인되지 않음: Inception의 TTA 격차 감소(P1, {eci(PT, family=HK, test="P1", backbone="inc")} pp). 14절에서 본 '
          '것처럼 holdout에서는 A의 격차가 작았고 TTA가 반대쪽으로 넘쳤다.\n'
          '- E − D(P3)는 eval1000과 holdout 모두 판단 보류다. 회전의 추가 이득은 두 데이터 어디에서도 확인되지 않았다.\n')
    w('**탐색적 검정**\n')
    rows = []
    for r in N._df(H4F).itertuples():
        if not isinstance(r.verdict, str) or not r.verdict:
            continue
        k = dict(backbone=r.backbone, statistic=r.statistic)
        rows.append(['H4', BB_NAME[r.backbone], txt(H4F, 'statistic', **k), eci(H4F, **k), f"**{txt(H4F, 'verdict', **k)}**"])
    w(table(['가설', '백본', '통계량', '추정값 (pp) [95% CI]', '판정 (보정 전 CI 기준)'], rows) + '\n')
    if nrows(H6F):
        w('H6(반복 복원의 부작용) 12칸은 15절, H7(화질 vs 탐지) 90개 비교는 16절에 있다.\n')
    w('**효과 크기 먼저 읽기.** 통계적으로 유의한 결과 중에도 크기가 아주 작은 것이 있다. 예를 들어 E − A의 평균 recall '
      f'차이(MobileNet {eci(PT, family="eval1000 주 검정 (Holm 10개)", test="P2", backbone="mob")} pp)는 0보다 크다고 말할 '
      '수 있다. 하지만 1 pp보다 훨씬 작다. 반대로 TTA의 격차 감소(P1)는 수 pp 크기다. 발표에서는 "유의하다"보다 "얼마나 '
      '바뀌었나"를 먼저 말하는 것이 정확하다.\n')


# ======================================================================================== compound (Exp2)
CMP_KO = {'0+90': '0° + 90°', '45+135': '45° + 135°', '0+45': '0° + 45°', '90+45': '90° + 45°'}
SVC_PAIRS = ['E − A', 'E − D', 'C − A', 'D − A', 'F − A', 'B − A', 'E − C']


def tbl_compound(bb, setting):
    rows = []
    for k in CMP_TYPES:
        kk = dict(backbone=bb, setting=setting, compound_type=k)
        r = [CMP_KO[k]] + [g(CP, method=m, stat='recall', **kk) for m in M_ALL]
        r.append(eci(CP, method='E', stat='d_vs_A', **kk))
        r.append(eci(CP, method='C', stat='d_vs_A', **kk))
        rows.append(r)
    r = ['(참고) 단일 21 px 4방향 평균'] + [D21(bb, m, 'macro') for m in M_ALL] + \
        [V21(bb, 'E', 'dMacro', ci=True), V21(bb, 'C', 'dMacro', ci=True)]
    rows.append(r)
    return table(['복합 블러 종류'] + [M_LBL[m] for m in M_ALL] + ['E − A (pp) [95% CI]', 'C − A (pp) [95% CI]'], rows)


def tbl_svc(setting):
    rows = []
    for bb in BBS:
        for c in SVC_PAIRS:
            kk = dict(backbone=bb, setting=setting, contrast=c)
            rows.append([BB_NAME[bb], c, eci(SVC, what='single21_mean', **kk), eci(SVC, what='compound_mean', **kk),
                         eci(SVC, what='compound_minus_single', **kk)])
    return table(['백본', '비교', '단일 21 px 4방향 평균 차이 (pp)', '복합 4종 평균 차이 (pp)', '복합 − 단일 (pp) [95% CI]'],
                 rows)


def sec11(w, interp):
    w('## 11. 복합 방향 블러 실험 결과 (Exp2)\n')
    w('두 방향의 직선 블러를 차례로 적용했다(8절). **주 비교는 PSNR 맞춤 설정**이다. 보정용 200장에서 복합 블러의 평균 PSNR을 '
      '단일 21 px 블러와 같게 맞췄으므로, "손상 정도가 비슷할 때 복합 블러에서 순차 복원이 더 유리한가"를 볼 수 있다. '
      '값은 recall(%)이고 괄호는 95% CI다. 그림 8은 단일 vs 복합 비교, 그림 S3은 종류별 recall을 보여 준다.\n')
    w('### 11-1. PSNR 맞춤 복합 블러 (주 비교)\n')
    for bb in BBS:
        w(f'**{BB_NAME[bb]}**\n')
        w(tbl_compound(bb, 'psnr') + '\n')
    w('### 11-2. 단일 블러와 복합 블러에서의 개선량 비교 (PSNR 맞춤)\n')
    w('"복합 − 단일"이 양수면 그 방법의 A 대비 이득이 복합 블러에서 더 크다는 뜻이다. E − A 행의 "복합 − 단일"이 사전에 '
      '정한 주 검정 P5다(Holm 보정 결과는 18절).\n')
    w(tbl_svc('psnr') + '\n')
    interp(w)
    if not (N._df(CP).setting == 'same').any() or len(N._df(SVC).query("setting=='same'")) < 14:
        w('### 11-3. 같은 길이(21 + 21 px) 복합 블러 (보조)\n\n아직 실행 중이다.\n')
        return
    w('### 11-3. 같은 길이(21 + 21 px) 복합 블러 (보조)\n')
    w('각 방향 21 px를 그대로 두 번 적용했다. 손상이 단일 21 px보다 훨씬 크므로(보정 PSNR은 8절 표) 단일 블러와의 차이에는 '
      '"블러가 더 강하다"는 효과가 섞여 있다. 참고용으로만 본다.\n')
    for bb in BBS:
        w(f'**{BB_NAME[bb]}**\n')
        w(tbl_compound(bb, 'same') + '\n')
    w(tbl_svc('same') + '\n')
    interp11_same(w)


# ======================================================================================== Exp3 + H6
def sec15(w, interp):
    w('## 15. 과복원 및 부작용 분석 (Exp3, H6)\n')
    w('블러가 없는 선명 원본에 복원을 적용하면, 복원기가 "고칠 것이 없는" 이미지를 어떻게 바꾸는지 볼 수 있다. 원본보다 '
      'recall이 떨어지거나 FP가 늘면 부작용이다. 반복 복원(D, E, F)은 생성기를 두 번 거치므로 부작용이 더 클 수 있다(H6).\n')
    w('### 15-1. 선명 원본에 복원을 적용했을 때 (eval1000)\n')
    w('recall은 전체 GT 기준이다. "원본 대비"는 같은 이미지의 선명 원본 탐지 결과와 비교한 차이, "원본 탐지 손실 / 새로 탐지"는 '
      '원본에서는 찾았는데 복원 후 놓친 물체 수와 그 반대의 수다. PSNR·SSIM·LPIPS는 선명 원본과 비교한 값이다(LPIPS는 낮을수록 '
      '원본에 가깝다).\n')
    w(f'선명 원본(복원 없음): recall {g(RM, "recall", "{:.1f}", 100, dataset="eval", model_tag="none", condition="sharp")}%, '
      f'mAP50-95 {g(RM, "map50_95", "{:.1f}", 100, dataset="eval", model_tag="none", condition="sharp")}%, FP '
      f'{gi(RM, "fp", dataset="eval", model_tag="none", condition="sharp")}개.\n')
    w(tbl_sharp() + '\n')
    w('### 15-2. H6 검정: 반복 복원이 선명 원본·약한 블러(11 px)에서 A보다 나쁜가\n')
    w('사전에 정한 12칸(2 조건 × 2 백본 × D, E, F)을 한 묶음으로 Holm 보정했다. 예측은 "차이 < 0"이다.\n')
    w(tbl_h6() + '\n')
    w('### 15-3. 물체 크기별 (선명 원본, A 대비 recall 변화)\n')
    rows = []
    for bb in BBS:
        for m in ('C', 'D', 'E', 'F'):
            rows.append([BB_NAME[bb], M_LBL[m]] + [eci(GD, backbone=bb, method=m, group=f'size:{s}', stat='sharp_d_vs_A')
                                                    for s in ('small', 'medium', 'large')])
    w(table(['백본', '방법', 'small (pp) [95% CI]', 'medium', 'large'], rows) + '\n')
    interp(w)


# ======================================================================================== H7
H7_FAM = {'single': '단일 21 px', 'compound_psnr': '복합(PSNR 맞춤)', 'sharp': '선명 원본'}


def cond_ko(c):
    """'dir_a045_l21' -> '단일 45°', 'cdir_a000+045_l14.83+14.83' -> '복합 0° + 45°', 'sharp' -> '선명 원본'"""
    if c == 'sharp':
        return '선명 원본'
    kind, ang = c.split('_')[:2]
    angs = ' + '.join(f'{int(a)}°' for a in ang[1:].split('+'))
    return ('단일 ' if kind == 'dir' else '복합 ') + angs


def sec16(w, interp):
    w('## 16. 화질 지표와 탐지 성능의 관계 (H7)\n')
    w('각 방법(B~F)을 같은 조건의 A와 비교해 PSNR 변화와 recall 변화를 함께 계산했다. 비교 수는 9개 조건(단일 21 px 4방향, '
      'PSNR 맞춤 복합 4종, 선명 원본) × 2 백본 × 5 방법 = 90개다. 사전 규칙: PSNR 변화와 recall 변화의 95% CI가 **둘 다** 0을 '
      '벗어나고 부호가 반대인 비교가 하나라도 있으면 H7 지지다(보정 전 CI, 탐색적). 그림 9가 90개 비교를 한 장에 보여 준다.\n')
    h = N._df(H7F)
    rows = []
    for (bb, fam), sub in h.groupby(['backbone', 'family'], sort=False):
        rows.append([BB_NAME[bb], H7_FAM.get(fam, fam), len(sub), int((sub.psnr_sig > 0).sum()), int((sub.psnr_sig < 0).sum()),
                     int((sub.recall_sig > 0).sum()), int((sub.recall_sig < 0).sum()), int(sub.opposite.sum()),
                     int(sub.psnr_sig_recall_same.sum())])
    w(table(['백본', '조건', '비교 수', 'PSNR 유의 ↑', 'PSNR 유의 ↓', 'recall 유의 ↑', 'recall 유의 ↓', '방향 반대 (H7 사례)',
             'PSNR과 recall 같은 방향'], rows) + '\n')
    opp = h[h.opposite]
    if len(opp):
        w('**PSNR과 recall이 반대 방향으로 유의하게 움직인 비교**\n')
        rows = []
        for r in opp.itertuples():
            k = dict(backbone=r.backbone, condition=r.condition, method=r.method)
            rows.append([BB_NAME[r.backbone], cond_ko(r.condition), M_LBL[r.method],
                         eci(H7F, '{:+.2f}', 1, 'dpsnr', 'dpsnr_lo', 'dpsnr_hi', **k),
                         eci(H7F, '{:+.1f}', 100, 'drecall', 'drecall_lo', 'drecall_hi', **k),
                         g(H7F, 'dmap50_95', '{:+.1f}', 100, **k)])
        w(table(['백본', '조건', '방법 (A와 비교)', 'PSNR 변화 (dB) [95% CI]', 'recall 변화 (pp) [95% CI]',
                 'mAP50-95 변화 (pp)'], rows) + '\n')
    rows = []
    for sub in ('all', 'mob', 'inc'):
        for x in ('dpsnr', 'dssim', 'dlpips'):
            k = dict(subset=sub, x=x, y='drecall')
            k2 = dict(subset=sub, x=x, y='dmap50_95')
            rows.append([{'all': '전체', 'mob': 'MobileNet', 'inc': 'Inception'}[sub], x[1:].upper(),
                         gi(H7S, 'n', **k), g(H7S, 'spearman_rho', '{:+.2f}', 1, **k),
                         g(H7S, 'spearman_rho', '{:+.2f}', 1, **k2)])
    w('**순위 상관(Spearman, 기술 통계).** 90개 비교에서 화질 변화와 탐지 변화가 같은 순서로 움직이는지 본다. 비교끼리 '
      '독립이 아니므로(같은 이미지를 공유) p값은 적지 않는다.\n')
    w(table(['범위', '화질 지표 변화', '비교 수', 'recall 변화와의 ρ', 'mAP50-95 변화와의 ρ'], rows) + '\n')
    interp(w)


# ======================================================================================== latency
def sec17(w, env, interp):
    w('## 17. 연산 비용 및 실시간 활용 가능성\n')
    w('**측정 방법.**\n'
      f'- {env["gpu"]} 한 대에서 다른 GPU 작업이 없을 때 쟀다. 방법마다 새 프로세스를 띄우고, eval1000의 앞 '
      '100장(21 px 0° 블러)으로 측정했다. 측정 전에 10장으로 워밍업했다. 배치 1이다.\n'
      '- 복원 결과 캐시를 쓰지 않았다. 각 방법을 처음부터 끝까지 실제로 실행한 시간이다(예: C는 G를 두 번 실제로 호출).\n'
      '- "순수 생성기"는 G 호출 한 번의 CUDA 이벤트 시간이고, "파이프라인"은 정규화·패딩·회전·평균·8비트 변환까지 포함한 '
      '복원 전체 시간이다. "YOLO 포함"은 복원 + YOLO11n 탐지까지의 시간이다.\n'
      '- FPS = 1000 / 평균 시간(ms). 이미지 크기는 COCO 원본(대개 640 × 480 안팎)이다.\n')
    w(tbl_latency() + '\n')
    w('**비용 대비 이득(21 px, A 대비).** 추가 시간은 파이프라인 평균 시간 차이다.\n')
    w(tbl_cost() + '\n')
    interp(w)


# ======================================================================================== hypotheses
H_TEXT = {
    'H1': ('TTA(C)는 A보다 \\|ΔR\\|이 작다', 'P1', 'P1: \\|ΔR_A\\| − \\|ΔR_C\\| > 0'),
    'H2': ('E는 A보다 4방향 평균 recall이 높다', 'P2', 'P2: 평균 recall E − A > 0'),
    'H3': ('E는 D보다 4방향 평균 recall이 높다', 'P3', 'P3: 평균 recall E − D > 0'),
    'H5': ('E의 이득은 복합 블러에서 더 크다', 'P5', 'P5: (E − A)복합 − (E − A)단일 > 0'),
}


def hyp_row(h):
    v = txt(HY, 'verdict', hypothesis=h)
    return v


def sec19(w):
    w('## 19. 연구 가설별 최종 판정\n')
    w('판정 규칙은 3절에 사전 고정한 것이다. 효과 크기와 95% CI는 eval1000(탐색 데이터)과 holdout(독립 데이터)을 '
      '백본별로 적었다. "통계 검정"의 p는 Holm 보정 값이다.\n')
    P = N._df(PT)
    rows = []
    for h in ('H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'H7'):
        if h in H_TEXT:
            exp, pid, stat = H_TEXT[h]
            eff, cis, tests = [], [], []
            for fam, fl in (('eval1000', 'eval'), ('holdout', 'holdout')):
                for bb in BBS:
                    sub = P[P.family.str.startswith(fam) & (P.test == pid) & (P.backbone == bb)]
                    if len(sub) != 1:
                        continue
                    k = dict(family=sub.family.iloc[0], test=pid, backbone=bb)
                    eff.append(f'{fl} {BB_NAME[bb][:3]} {g(PT, fmt="{:+.2f}", **k)}')
                    cis.append(f'{fl} {BB_NAME[bb][:3]} [{g(PT, "lo", "{:+.2f}", **k)}, {g(PT, "hi", "{:+.2f}", **k)}]')
                    tests.append(f'{fl} {BB_NAME[bb][:3]} p={pv(PT, "p_holm", **k)} ({txt(PT, "verdict", **k)})')
            actual = (f'칸 {gi(HY, "n_cells", hypothesis=h)}개 중 일치 {gi(HY, "n_match", hypothesis=h)}, '
                      f'반대 {gi(HY, "n_opposite", hypothesis=h)}, 판단 보류 {gi(HY, "n_hold", hypothesis=h)}')
            rows.append([f'{h} (주)', exp + f' ({stat})', actual, '<br>'.join(eff), '<br>'.join(cis),
                         '부트스트랩 양측, Holm<br>' + '<br>'.join(tests), f'**{hyp_row(h)}**'])
        elif h == 'H4':
            eff, cis = [], []
            for bb in BBS:
                k = dict(backbone=bb, statistic='ΔR(E) − ΔR(F), 21 px')
                eff.append(f'{BB_NAME[bb][:3]} {g(H4F, fmt="{:+.1f}", **k)}')
                cis.append(f'{BB_NAME[bb][:3]} [{g(H4F, "lo", "{:+.1f}", **k)}, {g(H4F, "hi", "{:+.1f}", **k)}]')
            rows.append(['H4 (탐색)', '순서(E vs F)에 따라 방향별 성능이 다르다 (ΔR(E) − ΔR(F)의 CI가 0을 벗어남)',
                         f'칸 {gi(HY, "n_cells", hypothesis=h)}개 중 일치 {gi(HY, "n_match", hypothesis=h)}',
                         '<br>'.join(eff), '<br>'.join(cis), '부트스트랩 95% CI(보정 전)', f'**{hyp_row(h)}**'])
        elif h == 'H6':
            if not nrows(H6F):
                rows.append(['H6 (탐색)', '반복 복원의 부작용', '실험 미완료', '', '', '', '미완료'])
                continue
            d6 = N._df(H6F)
            rows.append(['H6 (탐색)', '반복 복원(D, E, F)은 선명 원본·11 px에서 A보다 recall이 낮다 (12칸, 예측 < 0)',
                         f'칸 {gi(HY, "n_cells", hypothesis=h)}개 중 일치 {gi(HY, "n_match", hypothesis=h)}, '
                         f'반대 {gi(HY, "n_opposite", hypothesis=h)}, 판단 보류 {gi(HY, "n_hold", hypothesis=h)}',
                         '15-2절 표', '15-2절 표', f'부트스트랩, Holm({len(d6)}칸)', f'**{hyp_row(h)}**'])
        elif not nrows(H7F) or len(N._df(HY).query("hypothesis=='H7'")) == 0:
            rows.append(['H7 (탐색)', '화질 vs 탐지', '실험 미완료', '', '', '', '미완료'])
        else:
            rows.append(['H7 (탐색)', '화질 개선이 탐지 개선으로 반드시 이어지지 않는다 (PSNR과 recall이 반대로 유의한 비교 ≥ 1)',
                         f'비교 {gi(HY, "n_cells", hypothesis=h)}개 중 반대 방향 {gi(HY, "n_match", hypothesis=h)}개, '
                         f'PSNR이 유의하게 움직인 비교 중 recall도 같은 방향인 것 {gi(HY, "n_opposite", hypothesis=h)}개',
                         '16절 표', '16절 표', '부트스트랩 95% CI(보정 전)', f'**{hyp_row(h)}**'])
    w(table(['가설', '예상', '실제 결과', '효과 크기 (pp)', '95% CI', '통계 검정', '최종 판정'], rows,
            align=['---'] * 7) + '\n')
    w('표의 "eval Mob"은 eval1000의 MobileNet, "holdout Inc"는 holdout의 Inception이다. "판단 보류"는 "효과가 없다"는 뜻이 '
      '아니다. 이 데이터로는 방향을 정할 수 없다는 뜻이다.\n')


# ======================================================================================== examples
def sec20(w, interp):
    w('## 20. 성공 및 실패 이미지 사례\n')
    p = os.path.join(RQ4, 'examples', 'cases.csv')
    if not os.path.exists(p):
        w('정성 사례는 아직 만들지 않았다.\n')
        return
    w('**고르는 규칙(결과를 보기 전에 고정, `RQ4_RUN_NOTES.md` 5절).** 물체 면적 32² 이상이고, 규칙에 맞는 후보 중 시드 0으로 '
      '무작위로 골랐다. 사례마다 최대 3장, 서로 다른 이미지다. 보기 좋은 것을 고르지 않았다. 이미지는 실험 코드로 다시 만든 '
      '실제 출력이다. 선명화나 편집은 하지 않았다. 다시 만든 이미지의 PSNR이 실험 기록과 0.01 dB 이내로 같은지 모두 확인했다'
      f'({int(N._df(EXR).ok.sum())}/{len(N._df(EXR))}개 통과, `examples/regeneration_check.csv`).\n')
    cc = N._df(EXC)
    w(table(['사례', '규칙', '후보 수 (물체×조건)', '후보 이미지 수'],
            [[r.case, r.rule, r.n_candidates, r.n_images] for r in cc.itertuples()]) + '\n')
    cs = pd.read_csv(p)
    rows = []
    for r in cs.itertuples():
        det = ' '.join(f'{m}{"✓" if getattr(r, f"{m}_detected") == 1 else "✗"}' for m in ('A', 'B', 'C', 'D', 'E', 'F'))
        rows.append([r.case, f'[{r.file}](examples/{r.file})', r.image_id, r.object_class, f'{r.ar_group} / {r.size_group}',
                     r.backbone, r.condition, det])
    w(table(['사례', '파일', 'COCO 이미지', '클래스', '형태 / 크기', '백본', '블러', '탐지 (✓ 성공, ✗ 실패)'], rows,
            align=['---'] * 8) + '\n')
    w('그림의 하늘색 실선은 대상 GT 박스, 빨간 점선은 같은 클래스로 score ≥ 0.25인 YOLO 탐지다. 각 칸 제목에 대상 물체의 '
      '탐지 여부, confidence, IoU를 적었다.\n')
    interp(w)


# ======================================================================================== appendix
def sec26(w):
    w('## 26. 부록\n')
    w('### 26-1. 실행 명령\n')
    w('```bash\n'
      'cd /root/DeblurGANv2 && PY=/root/envs/deblurgan/bin/python\n'
      '# 0) 검증: 단위 검사 29개, RQ3 결과 재현 100장, 처리 속도 확인\n'
      '$PY scripts/rq4_smoke.py unit && $PY scripts/rq4_smoke.py repro && $PY scripts/rq4_smoke.py compare\n'
      '# 1) 본 실험(이어서 실행 가능, 우선순위 T1 → T6; 재사용 45개 run은 reuse_map.csv)\n'
      '$PY scripts/run_rq4.py --workers 10\n'
      '# 2) 분석 전체: 객체 매칭 → 처리 시간(GPU 비었을 때) → 통계 → 그림 → 정성 사례 → 이 문서 → 수치 검사\n'
      'bash scripts/run_rq4_analysis.sh\n'
      '```\n')
    w('### 26-2. 실행 시간\n')
    rt = os.path.join(RQ4, 'metrics', 'run_times.csv')
    if os.path.exists(rt):
        d = pd.read_csv(rt)
        tier_ko = {'T1': 'T1 eval 21 px 핵심', 'T2': 'T2 holdout', 'T3': 'T3 복합(PSNR 맞춤)', 'T4': 'T4 11·31 px',
                   'T5': 'T5 선명 원본', 'T6': 'T6 복합(같은 길이)', 'ALL': '전체'}
        rows = [[tier_ko.get(r.tier, r.tier), r.n_jobs, r.n_runs, gi('metrics/run_times.csv', 'wall_clock_min', tier=r.tier),
                 gi('metrics/run_times.csv', 'sum_process_wall_s', tier=r.tier)] for r in d.itertuples()]
        w('GPU 하나에서 프로세스 10개를 동시에 돌렸다(작업마다 OMP 스레드 2개). 그래서 아래 시간은 다른 작업과 자원을 나눈 '
          '값이고, 17절의 단독 측정 시간과 비교하면 안 된다.\n')
        w(table(['단계', '작업 수', 'run 수', '경과 시간 (분)', '프로세스 시간 합 (초)'], rows) + '\n')
    at = os.path.join(RQ4, 'analysis_times.csv')
    if os.path.exists(at):
        d = pd.read_csv(at)
        w('분석 단계별 시간(`analysis_times.csv`). 처리 시간 측정(`rq4_latency.py`)은 GPU 실험이 끝난 직후 한 번만 했고, 그 뒤 문서를 다시 만들 때는 측정을 반복하지 않고 그 기록을 유지했다(`SKIP_LATENCY=1`).\n')
        w(table(['단계', '시간 (초)'], [[r.step, int(r.seconds)] for r in d.itertuples()]) + '\n')
    w('### 26-3. 파일 구조\n')
    w('```\n'
      'experiments/rq4/\n'
      '  RQ4_EXPERIMENT_PLAN.md, plan_lock.json   사전 계획서(잠금)와 SHA-256\n'
      '  RQ4_RUN_NOTES.md                         데이터·보정·smoke·실행 기록, 결과 전에 정한 분석 세부 규칙(5절)\n'
      '  RQ4_RESULTS.md, RQ4_numbers.json         이 문서와 문서 수치의 출처 목록\n'
      '  data/                                    holdout 791장 목록, 주석, ID 중복 검사\n'
      '  calibration/                             복합 블러 길이 보정(200장)과 순서 검사\n'
      '  smoke/                                   단위 검사, RQ3 재현 비교, 처리량\n'
      '  predictions/ , holdout/predictions/      run별 results.csv, per_image.csv, detections JSON, 로그, reuse_map.csv\n'
      '  object_level/                            객체 × run 탐지 행렬, 일치 검사\n'
      '  metrics/ , statistics/                   방향 지표, A 대비 차이, 복합, 형태, 전이, 선명 원본 / 주 검정, 가설 판정\n'
      '  latency/                                 처리 시간 원자료와 요약, 측정 환경\n'
      '  figures/                                 그림 1~11, S1~S3 (PNG 300 dpi + SVG)\n'
      '  examples/                                정성 사례 그림, 선정 기록, 재생성 검사\n'
      '```\n')
    w('### 26-4. 재현 방법\n'
      '- 블러 시드 0, 부트스트랩 시드 0(B = 2000), 사례 선정 시드 0이다. cudnn deterministic을 켰다.\n'
      '- `run_rq4.py`는 이미 끝난 run(이미지 수가 다 차고 탐지 JSON이 있는 run)을 건너뛴다. 같은 명령으로 이어서 실행할 수 있다.\n'
      '- 재사용한 RQ1·RQ3 run 45개는 `predictions/reuse_map.csv`에 원래 경로와 함께 적혀 있다. 원본 파일은 읽기만 했다.\n'
      '- 이 문서는 `python scripts/make_rq4_results_md.py`로 다시 만들 수 있고, `python scripts/rq4_numcheck.py`가 문서의 모든 '
      '수치를 원본 CSV에서 다시 계산해 대조한다.\n')
    w('### 26-5. 검증 기록\n')
    u, rc, ck = N._df(SMK_U), N._df(SMK_R), N._df(OL_CK)
    rows = [
        ['단위 검사(회전 정확성, 결정성, 기존 경로와 같은 출력, TTA 독립성, 순차 입력, 정규화, 파라미터 불변 등)',
         f'{int(u.ok.sum())}/{len(u)} 통과', '`smoke/unit_checks.csv`'],
        ['새 코드로 RQ1·RQ3 run을 100장 다시 돌려 이미지별 지표와 탐지 결과가 같은가', f'{int(rc.ok.sum())}/{len(rc)} 완전 일치',
         '`smoke/repro_compare.csv`'],
        ['객체 매칭 합계 == 공식 TP == 이미지별 TP 합, GT 수, 이미지 수', f'{int(ck.ok.sum())}/{len(ck)} run 일치',
         '`object_level/consistency_check.csv`'],
        ['holdout이 RQ1~RQ3 이미지와 겹치지 않는가', 'ID 중복 0건', '`data/id_check.json`'],
        ['복합 블러 보정이 목표 PSNR에 맞는가', '4종 모두 0.01 dB 이내', '`calibration/compound_calibration.json`'],
    ]
    if os.path.exists(os.path.join(RQ4, EXR)):
        e = N._df(EXR)
        rows.append(['정성 사례 이미지를 다시 만들었을 때 PSNR이 실험 기록과 같은가', f'{int(e.ok.sum())}/{len(e)} 통과',
                     '`examples/regeneration_check.csv`'])
    rows.append(['문서의 모든 소수가 데이터에서 다시 계산되는가', '`rq4_numcheck.py` 문제 0건일 때만 문서를 확정', '`RQ4_numbers.json`'])
    w(table(['검사', '결과', '파일'], rows, align=['---'] * 3) + '\n')


# ======================================================================================== story
def sec22(w):
    w('## 22. 기존 RQ1~RQ4를 연결한 전체 연구 스토리\n')
    w(table(['단계', '질문', '핵심 결과', '다음 질문으로 이어진 이유'], [
        ['RQ1', '블러의 강도·종류에 따라 탐지가 얼마나 망가지고, 어떤 복원이 가장 잘 되살리는가',
         '강한 블러일수록 탐지가 크게 떨어진다. 선형 블러에서는 DeblurGAN-v2(특히 Inception)가 탐지를 많이 되살린다. 커널을 '
         '아는 고전 방법은 궤적 블러에서 강하다. 평균 PSNR이 같아도 탐지 성능은 다를 수 있다',
         '선형 블러의 각도를 무작위로 뽑아서 "방향"의 효과는 평균 속에 섞여 보이지 않았다'],
        ['RQ2', '블러에 노이즈가 더해지면 어떻게 되는가', 'DeblurGAN-v2만으로는 salt & pepper 노이즈를 거의 처리하지 못한다. '
         'median 필터를 먼저 쓰면 대부분 회복된다', '복원 모델은 학습 때 보지 못한 입력 특성에 약하다는 것을 확인했다'],
        ['RQ3', '블러 방향과 물체 모양이 탐지에 어떤 영향을 주는가',
         '블러만 있을 때는 형태 × 방향 효과가 작게 있다. 그런데 DeblurGAN-v2 복원 뒤에는 **수직 블러가 수평 블러보다 덜 복구되어** '
         '방향 격차가 새로 생겼다. 입력을 90° 돌려 복원하면 격차의 부호가 뒤집혔다', '복원 모델의 방향 민감성을 추론 방법만 바꿔서 '
         '활용·완화할 수 있는지 묻게 되었다'],
        ['RQ4', '회전 기반 추론(TTA, 순차 복원)으로 방향 편향을 줄이면서 성능을 유지·개선할 수 있는가',
         '회전 TTA는 수평·수직 격차를 크게 줄였다. 평균 recall은 그대로였고, 수평 성능을 조금 내줬다. 회전 순차 복원의 평균 '
         '이득은 작았고 회전 없이 두 번 복원한 것과 구별되지 않았다. 첫 번째 복원의 방향이 편향의 부호를 정했다(자세한 수치는 '
         '23절)', '—'],
    ], align=['---'] * 4) + '\n')
    w('**한 줄로 잇기.** RQ1·RQ2는 "복원이 탐지를 얼마나 되살리는가"를 평균적으로 봤다. RQ3은 그 평균 속에 **방향에 따른 불균형**이 '
      '숨어 있음을 보였다. RQ4는 그 불균형을 **재학습 없이** 다루는 방법을 시험했다. 네 질문을 관통하는 교훈은 같다. 복원 '
      '모델은 PSNR 같은 평균 화질 지표만으로 평가하면 안 되고, **후속 작업(탐지)의 성능을 조건별로 나눠서** 봐야 한다.\n')
    w(f'RQ3의 방향 격차는 RQ4의 기준선(A)으로 그대로 이어진다. 21 px MobileNet의 ΔR {D21("mob", "A", "dR", "{:+.1f}")} pp는 '
      'RQ3 결과 파일을 재사용한 값이고, 새 코드로 100장을 다시 돌려 완전히 같은 결과가 나오는 것을 확인했다(26-5절).\n')


# ======================================================================================== interpretation (filled after results)
def _none(w):
    pass


INTERP = dict(i11=_none, i15=_none, i16=_none, i17=_none, i20=_none)


CONC_LATER = {}  # question number -> function(w) for answers that need the later experiments (6, 7, 9, 10)


def sec23(w):
    w('## 23. 최종 결론\n')
    w('요청서가 정한 열 가지 질문에 차례로 답한다. 수치는 21 px, eval1000 기준이고 괄호는 95% CI다. holdout 결과는 따로 표시했다.\n')
    PK, HK = 'eval1000 주 검정 (Holm 10개)', 'holdout 반복 검정 (Holm 8개)'
    h4 = lambda bb, st, fmt='{:+.1f}': g(H4F, fmt=fmt, backbone=bb, statistic=st)
    h4c = lambda bb, st: eci(H4F, backbone=bb, statistic=st)
    claim(rv(H4F, 'lo', backbone='mob', statistic='macro(E) − macro(F), 21 px (참고)') > 0 and
          rv(H4F, 'lo', backbone='inc', statistic='macro(E) − macro(F), 21 px (참고)') > 0, 'E macro > F macro')
    claim(D21v('mob', 'E', 'absdR') < D21v('mob', 'D', 'absdR') and D21v('inc', 'E', 'absdR') < D21v('inc', 'D', 'absdR'),
          'E gap < D gap (descriptive)')
    claim(V21v('mob', 'C', 'gap_improvement') > 2 * V21v('inc', 'C', 'gap_improvement'), 'mob gains more from TTA')
    vv = lambda fam, t, bb: raw(PT, q(family=fam, test=t, backbone=bb), 'verdict')
    claim(vv(PK, 'P1', 'mob') == vv(PK, 'P1', 'inc') == vv(HK, 'P1', 'mob') == '일치' and vv(HK, 'P1', 'inc') == '판단 보류'
          and vv(PK, 'P2', 'mob') == vv(PK, 'P2', 'inc') == '일치' and vv(HK, 'P2', 'mob') == vv(HK, 'P2', 'inc') == '판단 보류'
          and vv(HK, 'P3', 'mob') == vv(PK, 'P3', 'mob') == '판단 보류', 'conclusion verdict pattern')
    ans = {
        1: ('TTA는 방향 편향을 해결했는가?',
            f'**크게 줄였지만 "해결"은 아니다.** 21 px에서 수평·수직 격차 \\|ΔR\\|이 MobileNet {D21("mob", "A", "absdR")} → '
            f'{D21("mob", "C", "absdR")} pp, Inception {D21("inc", "A", "absdR")} → {D21("inc", "C", "absdR")} pp로 줄었다(P1 두 '
            '백본 모두 일치). 독립 holdout에서도 MobileNet은 같은 결과가 나왔다. 하지만 Inception은 holdout에서 격차 감소를 '
            '확인하지 못했다(TTA가 반대쪽으로 넘침). 또 물체 모양에 따른 차이(형태 상호작용 I)는 전혀 줄지 않았다(12절). 그리고 '
            '격차가 줄어든 것은 0° 성능을 내주고 90° 성능을 올린 결과다.'),
        2: ('그 과정에서 성능을 희생했는가?',
            f'**평균 성능은 유지됐고, 잘 되던 방향은 손해를 봤다.** 4방향 평균 recall 변화는 MobileNet '
            f'{V21("mob", "C", "dMacro", ci=True)}, Inception {V21("inc", "C", "dMacro", ci=True)} pp로 ±1 pp 안이다. '
            f'방향별 mAP50-95 평균의 변화도 {V21("mob", "C", "d_map50_95_mean_per_angle")} / '
            f'{V21("inc", "C", "d_map50_95_mean_per_angle")} pp로 작다. 하지만 0° recall은 {V21("mob", "C", "dR0")} / '
            f'{V21("inc", "C", "dR0")} pp 떨어졌다. 블러 방향이 항상 수평인 환경이라면 TTA는 손해다. 시간 비용은 17절에 있다.'),
        3: ('회전 순차 복원(Sequential, E)은 효과가 있었는가?',
            f'**아주 작은 효과만 있었다.** eval1000에서 평균 recall이 A보다 MobileNet '
            f'{eci(PT, fmt="{:+.2f}", family=PK, test="P2", backbone="mob")}, Inception '
            f'{eci(PT, fmt="{:+.2f}", family=PK, test="P2", backbone="inc")} pp 높았다(P2 일치). 하지만 holdout에서는 Holm 보정 후 '
            '유의하지 않았다. 격차는 MobileNet에서 '
            f'{V21("mob", "E", "gap_improvement")} pp만 줄었다. 처음 기대(2차 복원이 남은 수직 성분을 지워 격차를 메움)는 '
            '실현되지 않았다.'),
        4: ('효과는 "두 번 적용" 때문인가, "회전" 때문인가?',
            f'**평균 recall의 작은 이득은 "두 번 적용"으로 설명된다.** 회전 없이 두 번 복원한 D도 같은 크기만큼 좋아졌다(A 대비 '
            f'MobileNet D {V21("mob", "D", "dMacro")}, E {V21("mob", "E", "dMacro")} pp). E − D(P3)는 eval1000과 holdout 모두 '
            f'판단 보류다(MobileNet {eci(PT, fmt="{:+.2f}", family=PK, test="P3", backbone="mob")} pp). 회전의 몫은 방향 격차에서만 '
            f'조금 보인다(\\|ΔR\\| MobileNet D {D21("mob", "D", "absdR")}, E {D21("mob", "E", "absdR")} pp). 다만 이 차이는 사전 '
            '검정 대상이 아니었다.'),
        5: ('적용 순서가 결과를 바꾸는가?',
            f'**방향 결과는 크게 바뀐다(H4 지지).** ΔR(E) − ΔR(F)가 MobileNet {h4c("mob", "ΔR(E) − ΔR(F), 21 px")}, Inception '
            f'{h4c("inc", "ΔR(E) − ΔR(F), 21 px")} pp다. 첫 번째 복원의 방향이 격차의 부호를 정한다. 평균 recall도 E가 F보다 '
            f'조금 높았다(MobileNet {h4c("mob", "macro(E) − macro(F), 21 px (참고)")} pp, 참고 비교).'),
        8: ('어느 백본이 더 이득을 보는가?',
            f'**방향 편향이 큰 MobileNet이 TTA에서 훨씬 큰 이득을 본다.** 격차 감소량이 MobileNet '
            f'{V21("mob", "C", "gap_improvement")} pp, Inception {V21("inc", "C", "gap_improvement")} pp이고, 최악 방향 recall '
            f'이득도 {V21("mob", "C", "dWorst")} vs {V21("inc", "C", "dWorst")} pp다. Inception은 원래 평균 recall이 높고'
            f'(A {D21("inc", "A", "macro")}% vs MobileNet {D21("mob", "A", "macro")}%) 편향이 작아서, 고칠 여지 자체가 작다. holdout '
            '결과도 같은 방향이다(MobileNet은 재현, Inception은 불분명).'),
    }
    for i in range(1, 11):
        if i in ans:
            q_, a_ = ans[i]
            w(f'**{i}. {q_}**  \n{a_}\n')
        elif i in CONC_LATER:
            CONC_LATER[i](w)
        else:
            w(f'**{i}.** (해당 실험이 끝난 뒤 작성)\n')


def sec24(w):
    PK = 'eval1000 주 검정 (Holm 10개)'
    h4 = lambda bb: g(H4F, fmt='{:+.1f}', backbone=bb, statistic='ΔR(E) − ΔR(F), 21 px')
    w('## 24. 발표용 핵심 내용 요약\n')
    w('### 24-1. 한 문장 요약\n')
    w(f'> 회전 TTA(C)는 DeblurGAN-v2의 수평·수직 격차를 크게 줄였다(MobileNet {D21("mob", "A", "absdR")} → '
      f'{D21("mob", "C", "absdR")} pp). 평균 성능은 그대로였고, 대신 수평 성능을 조금 내줬다. 제안한 회전 순차 복원(E)의 '
      '이득은 작았고, 대부분 "두 번 복원" 효과였다. 그리고 첫 번째 복원의 방향이 편향의 부호를 정했다.\n')
    w('### 24-2. 발표 흐름 제안\n')
    w('그림 파일은 `experiments/rq4/figures/`에 있다(발표 자료 폴더에서는 `RQ4/graphs/`). 숫자는 21 px, eval1000, MobileNet 기준이고 괄호는 Inception이다.\n')
    rows = [
        ['1. 문제 (RQ3 요약)', '표준 복원(A)은 수평 블러를 수직 블러보다 잘 복구한다',
         f'ΔR {D21("mob", "A", "dR", "{:+.1f}")} pp ({D21("inc", "A", "dR", "{:+.1f}")} pp)', 'fig2_direction_recall_L21'],
        ['2. 아이디어', '이미지를 90° 돌리면 수직 블러가 수평 블러가 된다. 그래서 회전 TTA(C)와 회전 순차 복원(E)을 시험했다. '
         'B, D, F는 "회전만", "두 번만", "순서만 반대"를 떼어 보는 통제군이다', '-', 'fig1_pipelines'],
        ['3. 결과 ① TTA', '격차가 크게 줄었다. 평균은 그대로이고, 0°를 내주고 90°를 얻었다',
         f'\\|ΔR\\| {D21("mob", "A", "absdR")} → {D21("mob", "C", "absdR")} pp ({D21("inc", "A", "absdR")} → '
         f'{D21("inc", "C", "absdR")}); 0° {V21("mob", "C", "dR0")}, 90° {V21("mob", "C", "dR90")} pp',
         'fig3_abs_gap_L21, fig4_mean_vs_gap_L21'],
        ['4. 결과 ② 순차 복원', 'E의 평균 이득은 작고, 회전 없이 두 번 복원한 D와 같았다',
         f'E − A {V21("mob", "E", "dMacro", "{:+.2f}")}, D − A {V21("mob", "D", "dMacro", "{:+.2f}")} pp; '
         f'E − D {g(PT, fmt="{:+.2f}", family=PK, test="P3", backbone="mob")} pp(판단 보류)', 'fig5_mean_vs_worst_L21'],
        ['5. 결과 ③ 순서', '같은 두 단계라도 순서를 바꾸면 방향 편향의 부호가 뒤집힌다(E vs F)',
         f'ΔR(E) − ΔR(F) {h4("mob")} pp ({h4("inc")})', 'fig2_direction_recall_L21'],
        ['6. 결과 ④ 강도·복합 블러', '블러가 길수록 E의 이득이 조금 커졌다. 복합 블러에서는 이득이 커졌지만 D도 함께 커졌다',
         f'복합 E − A {SV("mob", "E − A", "compound_mean", ci=False)}, D − A {SV("mob", "D − A", "compound_mean", ci=False)} pp',
         'fig6_length_sensitivity, fig8_single_vs_compound'],
        ['7. 결과 ⑤ 부작용·화질', '선명한 사진에 걸어도 탐지는 거의 그대로였다. PSNR이 높은 방법이 탐지도 좋은 것은 아니다',
         f'선명 원본 변화 0.5 pp 미만; PSNR·recall 반대 {int(N._df(H7F).opposite.sum())}/90',
         'figS2_sharp_original, fig9_quality_vs_detection'],
        (['8. 비용', '생성기를 두 번 부르면 1.5~2배 느리다. YOLO까지 30 FPS를 넘는 것은 MobileNet A뿐이다',
          f'A {L("mob", "A", "pipeline_ms_mean")} ms → C {L("mob", "C", "pipeline_ms_mean")}, D '
          f'{L("mob", "D", "pipeline_ms_mean")}, E {L("mob", "E", "pipeline_ms_mean")} ms', 'fig10_accuracy_vs_cost']
         if exists(LS) else ['8. 비용', '17절 참고(처리 시간)', '-', 'fig10_accuracy_vs_cost']),
        ['9. 결론·한계', 'MobileNet 결과는 독립 holdout에서 다시 나왔다. Inception의 TTA 격차 감소는 holdout에서 확인되지 않았다. '
         '모든 데이터가 COCO val2017이다', '-', 'figS1_holdout_direction_recall'],
    ]
    w(table(['슬라이드', '말할 내용', '핵심 숫자', '그림'], rows) + '\n')
    w('### 24-3. 꼭 강조할 것\n')
    w('- **"격차 감소"와 "성능 향상"은 다르다.** TTA는 격차를 줄였지만 평균 recall은 거의 그대로였다. 잘 되던 방향의 성능을 '
      '약한 방향으로 옮긴 것에 가깝다.\n'
      '- **통제군(D, F)이 결론을 바꿨다.** D가 없었다면 E의 이득을 "회전 덕분"이라고 잘못 말했을 것이다. F가 없었다면 순서가 '
      '방향을 정한다는 것을 몰랐을 것이다.\n'
      '- **결과를 보기 전에 가설·검정·판정 규칙을 고정했고, 불리한 결과도 그대로 적었다**(H3 판단 보류, Inception holdout 불일치, '
      'MobileNet D의 선명 원본 손실).\n')
    w('### 24-4. 피해야 할 표현\n')
    rows = [
        ['"TTA가 방향 편향을 해결했다"', '"격차를 크게 줄였다(MobileNet). 형태별 차이는 줄지 않았다"'],
        ['"제안한 Sequential이 효과가 있다"', '"평균 recall이 아주 조금 올랐지만, 두 번 복원한 D와 구별되지 않았다"'],
        ['"GAN이 방향별 블러 성분을 분리해 제거한다"', '"탐지 결과에서 이런 패턴이 보였다. 생성기 내부는 확인하지 않았다"'],
        ['"새로운 알고리즘이다"', '"회전 TTA는 널리 쓰는 기법이고, 이 조합의 선행 연구는 확인하지 않았다"'],
        ['"유의하지 않으니 효과가 없다 / 성능이 같다"', '"이 자료로는 판단할 수 없다(CI가 0을 포함)"'],
        ['"다른 데이터셋에서도 검증했다"', '"RQ1~RQ3에 쓰지 않은 COCO 이미지 791장에서 다시 검정했다"'],
    ]
    w(table(['피할 말', '대신 쓸 말'], rows) + '\n')


QA_EXTRA = []  # (question, answer-builder) pairs that need the later experiments; appended after those results


def _qa_extra():
    PK = 'eval1000 주 검정 (Holm 10개)'
    out = []
    out.append(('복합 블러에서 E가 더 좋아졌으니, 결국 제안한 방법이 성공한 것 아닌가요?',
                lambda w: f'복합 블러에서 E − A가 MobileNet {SV("mob", "E − A", "compound_mean")} pp로 커진 것은 맞습니다(H5 '
                          f'지지). 하지만 회전 없이 두 번 복원한 D도 {SV("mob", "D − A", "compound_mean")} pp로 거의 같이 '
                          f'좋아졌습니다. E와 D의 직접 차이는 {SV("mob", "E − D", "compound_mean", fmt="{:+.2f}")} pp(MobileNet), '
                          f'{SV("inc", "E − D", "compound_mean", fmt="{:+.2f}")} pp(Inception, CI가 0 포함)입니다. 그래서 효과의 '
                          '대부분은 "생성기를 한 번 더 통과"한 것이고, 회전의 추가 몫은 있더라도 작다고 답하겠습니다.'))
    out.append(('PSNR을 맞췄다면서 왜 복합 블러는 단일 블러보다 탐지가 잘 되나요?',
                lambda w: f'PSNR은 픽셀 오차의 평균일 뿐이라서, 같은 PSNR이어도 탐지에 주는 피해는 다를 수 있습니다. 블러만 있을 '
                          f'때 recall이 복합 블러 {g(CP, backbone="mob", setting="psnr", compound_type="0+45", method="0", stat="recall")}'
                          f'~{g(CP, backbone="mob", setting="psnr", compound_type="0+90", method="0", stat="recall")}%, 단일 21 px '
                          f'{D21("mob", "0", "macro")}%였습니다. 복합 블러는 한 단계가 13~15 px로 짧습니다. 그래서 윤곽이 덜 '
                          '지워진다는 설명이 가능하지만, 확인한 것은 아닙니다. 그래서 복합 블러 결과는 "같은 손상 수준"이 아니라 '
                          '"같은 PSNR 수준"에서의 비교로만 해석했습니다.'))
    out.append(('선명한 사진에 복원을 걸면 오히려 손해 아닌가요?',
                lambda w: f'이번 실험에서는 여섯 방법 모두 선명 원본 대비 recall 변화가 0.5 pp 안이었습니다. 다만 두 번 복원(D)은 '
                          f'원본에서 찾던 물체를 더 많이 놓치고(MobileNet {gi(SH, "lost_vs_original", backbone="mob", method="D")}개, '
                          f'A는 {gi(SH, "lost_vs_original", backbone="mob", method="A")}개), 새로 찾는 물체도 늘었습니다. MobileNet '
                          f'D는 A보다 {g(H6F, fmt="{:+.2f}", condition="sharp", backbone="mob", method="D")} pp 낮았고, 이것은 Holm '
                          '보정 후에도 유의했습니다. 블러가 없는 입력까지 항상 두 번 복원하는 것은 권하지 않습니다.'))
    out.append(('그럼 PSNR이 높은 방법을 고르면 되지 않나요?',
                lambda w: f'대체로는 같은 방향입니다(90개 비교의 순위 상관 ρ = '
                          f'{g(H7S, "spearman_rho", "{:+.2f}", 1, subset="all", x="dpsnr", y="drecall")}). 하지만 방법끼리 차이가 '
                          f'작을 때는 뒤집혔습니다. 21 px에서 PSNR이 가장 높은 것은 TTA였지만, 평균 recall이 가장 높은 것은 PSNR이 '
                          f'더 낮은 D·E였습니다. PSNR과 recall이 반대로 유의하게 움직인 비교도 {int(N._df(H7F).opposite.sum())}개 '
                          '있었습니다. 탐지가 목적이면 탐지 성능을 직접 재야 합니다.'))
    out.append(('"판단 보류"가 많은데, 그냥 "효과 없음"이라고 하면 안 되나요?',
                lambda w: '안 됩니다. 판단 보류는 95% CI가 0을 포함한다는 뜻입니다. 효과가 0이라는 증거가 아닙니다. 예를 들어 '
                          f'E − D(P3)는 MobileNet {eci(PT, fmt="{:+.2f}", family=PK, test="P3", backbone="mob")} pp입니다. 이 '
                          '구간 안의 작은 이득이나 손실은 이 자료로 배제할 수 없습니다. 다만 구간이 좁기 때문에 "있더라도 0.2 pp '
                          '안팎의 작은 차이"라고는 말할 수 있습니다.'))
    out.append(('블러 길이가 바뀌어도 결론이 같나요?',
                lambda w: f'방향은 같았습니다. TTA는 11·21·31 px 모두 격차를 1.5 pp 아래로 줄였습니다. E의 평균 이득은 블러가 '
                          f'길수록 조금 커졌습니다(MobileNet {VL("mob", "E", "dMacro", 11, "{:+.2f}")} → '
                          f'{VL("mob", "E", "dMacro", 31, "{:+.2f}")} pp). 다만 길이별 비교는 사전 주 검정이 아니고, Inception '
                          f'31 px에서는 TTA의 평균 recall이 조금 낮았습니다({VL("inc", "C", "dMacro", 31, "{:+.2f}", ci=True)} pp).'))
    if exists(LS) and exists(CB):
        out.append(('TTA나 순차 복원은 시간이 두 배 가까이 드는데, 실제로 쓸 수 있나요?',
                    lambda w: f'RTX 4090, 배치 1 기준으로 MobileNet A는 복원만 {L("mob", "A", "pipeline_ms_mean")} ms, YOLO까지 '
                              f'{L("mob", "A", "fps_e2e")} FPS였습니다. TTA는 {L("mob", "C", "pipeline_ms_mean")} ms, YOLO까지 '
                              f'{L("mob", "C", "fps_e2e")} FPS로 떨어집니다. 평균 recall 이득이 1 pp도 안 되므로 평균 성능만 '
                              '보면 쓸 이유가 약합니다. 다만 TTA의 두 번 호출은 서로 독립이라 배치로 묶으면 시간을 줄일 수 있습니다. '
                              '이번에는 그 시간을 재지 않았습니다. 최악 방향 성능이 중요한 경우에만 검토할 가치가 있다고 답하겠습니다.'))
    return out


def sec25(w):
    w('## 25. 교수님 예상 질문 및 답변\n')
    PK = 'eval1000 주 검정 (Holm 10개)'
    k = TRk('mob', 'A→E')
    qa = [
        ('TTA 가중치를 왜 0.5:0.5로 고정했나요? 결과를 보고 더 좋은 비율을 고르면 되지 않나요?',
         '테스트 데이터를 보고 비율을 고르면 그 데이터에만 맞춘 결과가 됩니다(과적합). 그래서 계획서에서 0.5:0.5로 고정했고, '
         '다른 비율은 시험하지 않았습니다. 다른 비율을 쓰려면 보정용 데이터에서 고른 뒤, 따로 둔 테스트 데이터에서 확인해야 '
         '합니다.'),
        ('TTA가 방향 격차를 줄였다는데, 그럼 성능이 좋아진 건가요?',
         f'평균 recall은 거의 그대로입니다(MobileNet A {D21("mob", "A", "macro")}% → C {D21("mob", "C", "macro")}%). 0° '
         f'recall을 {V21("mob", "C", "dR0")} pp 잃고 90° recall을 {V21("mob", "C", "dR90")} pp 얻은 결과입니다. 그래서 '
         '"성능 개선"이 아니라 "전체 성능 유지 및 격차 감소"로 분류했습니다. 대신 가장 나쁜 방향의 recall은 '
         f'{V21("mob", "C", "dWorst")} pp 좋아졌습니다. 어떤 방향의 블러가 올지 모르는 상황에서 최악의 경우를 줄여 준다는 '
         '의미가 있습니다.'),
        ('회전 순차 복원(E)이 통계적으로 유의하게 좋은데, 왜 효과가 작다고 하나요?',
         f'같은 이미지 1,000장, GT 7,574개, 4방향을 짝지어 비교하므로 아주 작은 차이도 유의하게 나옵니다. E − A는 MobileNet '
         f'{V21("mob", "E", "dMacro")} pp이고, 개수로는 4방향을 합친 {gi(TR, "n", **k)}개(물체 × 방향) 중 순증가 '
         f'{gi(TR, "net", **k)}개입니다. "0보다 크다"는 것은 말할 수 있지만 "실용적으로 큰 개선"이라고 하기는 어렵습니다.'),
        ('E와 D(회전 없이 두 번)의 차이가 없다면, 회전은 의미가 없는 건가요?',
         f'평균 recall에서는 차이를 확인하지 못했습니다(P3 판단 보류, MobileNet E − D '
         f'{eci(PT, fmt="{:+.2f}", family=PK, test="P3", backbone="mob")} pp). 그러니 E의 작은 이득은 "회전" 때문이라기보다 '
         f'"두 번 복원" 때문일 가능성이 있습니다. 물체 단위로 보면 D→E에서 새로 찾은 물체 '
         f'{gi(TR, "gained", **TRk("mob", "D→E"))}개와 놓친 물체 {gi(TR, "lost", **TRk("mob", "D→E"))}개가 거의 같습니다. '
         '회전은 어떤 물체를 찾을지를 바꾸지만 더 많이 찾게 하지는 않았습니다.'),
        ('순서만 바꾼 E와 F의 방향 결과가 왜 정반대인가요?',
         f'방향 격차는 첫 번째 복원의 방향이 거의 정했습니다. E(1차가 원래 방향)는 ΔR {D21("mob", "E", "dR", "{:+.1f}")} pp로 '
         f'A({D21("mob", "A", "dR", "{:+.1f}")})와 비슷하고, F(1차가 회전)는 {D21("mob", "F", "dR", "{:+.1f}")} pp로 '
         f'B({D21("mob", "B", "dR", "{:+.1f}")})와 비슷합니다. 1차 복원이 블러의 대부분을 처리하고 2차 복원은 결과를 조금만 '
         '바꾼다고 해석할 수 있습니다. 다만 생성기 내부를 분석하지 않았으므로 이것은 해석이지 증명이 아닙니다.'),
        ('그럼 GAN이 방향별 블러 성분을 분리해서 지운다는 뜻인가요?',
         '그렇게 말할 수 없습니다. 이 실험은 최종 탐지 결과만 봤고, 생성기 내부의 특징이나 주파수 성분은 분석하지 않았습니다. '
         '"생성기가 입력 방향에 민감하다"는 것까지만 확인했습니다.'),
        ('왜 mAP 대신 recall로 통계 검정을 했나요?',
         'mAP는 데이터셋 전체 예측의 점수 순위로 계산되는 값이라 이미지별로 나눠 다시 뽑기 어렵습니다. recall은 물체마다 '
         '"찾았다/못 찾았다"로 나뉘므로 이미지 단위로 다시 뽑아 신뢰구간을 낼 수 있습니다. mAP는 표에 기술 통계로 함께 '
         f'적었습니다(예: MobileNet E − A의 방향 평균 mAP50-95 변화 '
         f'{V21("mob", "E", "d_map50_95_mean_per_angle")} pp).'),
        ('부트스트랩을 왜 물체가 아니라 이미지 단위로 했나요?',
         '한 이미지 안의 물체들은 같은 블러와 같은 복원 결과를 공유하므로 서로 독립이 아닙니다. 물체 단위로 다시 뽑으면 '
         '실제보다 신뢰구간이 좁아져서 우연한 차이를 유의하다고 잘못 판단할 수 있습니다.'),
        ('Holm 보정은 왜 했고, 왜 10개를 한 묶음으로 했나요?',
         '검정을 여러 번 하면 우연히 유의한 결과가 하나쯤 나올 확률이 커집니다. 결과를 보기 전에 정한 주 검정 10개(P1~P5 × '
         '두 백본)를 한 묶음으로 보정했습니다. 나머지 표의 신뢰구간은 보정하지 않은 값이라고 문서에 적었습니다.'),
        ('45° 회전은 왜 시험하지 않았나요?',
         '45° 회전은 픽셀 보간이 필요해 이미지가 흐려지고 모서리가 잘립니다. 회전 자체가 손상을 만들면 복원 효과와 구분할 수 '
         '없습니다. 90° 회전은 픽셀 위치만 바꾸므로 정확히 되돌릴 수 있습니다(검증 1번).'),
        ('회전 증강으로 모델을 다시 학습하면 더 좋지 않나요?',
         '그럴 가능성이 있습니다. 하지만 이번 질문은 "재학습 없이 추론 방법만 바꿔서"였습니다. 재학습은 데이터와 시간이 많이 '
         '들고 다른 성능도 바뀔 수 있습니다. 재학습과 TTA의 비교는 후속 연구로 남깁니다.'),
        ('RQ3 결과를 재사용한 것은 공정한가요?',
         '새 코드로 100장을 다시 돌려 이미지별 PSNR·SSIM·LPIPS·TP·FP와 탐지 결과가 **완전히 같은 경우에만** 재사용했습니다'
         f'({int(N._df(SMK_R).ok.sum())}/{len(N._df(SMK_R))}개 일치). 재사용한 run과 원래 경로는 '
         '`predictions/reuse_map.csv`에 있습니다.'),
        ('생성기를 train 모드로 돌린 것은 문제가 없나요?',
         '원본 저장소의 `predict.py`가 그렇게 돌립니다(이미지마다 정규화 통계를 계산). 기울기를 계산하지 않으므로 가중치는 '
         '바뀌지 않고, 실제로 파라미터 해시가 실험 전후로 같았습니다(검증 15번). RQ3에서 eval 모드를 시험했을 때는 복원 '
         '효과가 거의 사라져서, RQ1~RQ3과 같은 방식을 유지했습니다.'),
        ('이 방법을 새로운 알고리즘이라고 할 수 있나요?',
         '그렇게 주장하지 않습니다. 회전 TTA와 반복 적용은 흔한 아이디어이고, 같은 방법이 기존 연구에 있는지 체계적으로 '
         '조사하지 않았습니다. 이 연구의 기여는 "복원 모델의 방향 편향"이라는 구체적인 문제에 대해, 두 대조군(D, F)과 사전에 '
         '정한 검정으로 이 방법들을 공정하게 비교한 것입니다.'),
        ('가장 나쁜 방향의 성능만 보면 E와 C 중 무엇이 낫나요?',
         f'MobileNet에서는 C가 낫습니다(P4: E − C {eci(PT, fmt="{:+.1f}", family=PK, test="P4", backbone="mob")} pp, '
         f'{txt(PT, "verdict", family=PK, test="P4", backbone="mob")}). Inception에서는 '
         f'{eci(PT, fmt="{:+.1f}", family=PK, test="P4", backbone="inc")} pp로 보정 후 '
         f'"{txt(PT, "verdict", family=PK, test="P4", backbone="inc")}"입니다. 최악 방향을 지키는 것이 목표라면 TTA가 더 '
         '적합합니다.'),
    ]
    HK = 'holdout 반복 검정 (Holm 8개)'
    hd = lambda bb, m, st: g(DM, fmt='{:+.1f}', dataset='holdout', length=21, population='all', backbone=bb, method=m, stat=st)
    qa += [
        ('holdout은 왜 필요했고, 결과는 어땠나요?',
         'RQ4 질문은 eval1000에서 나온 RQ3 결과를 보고 만들었습니다. 그래서 같은 1,000장에서 다시 확인하면 "이 데이터에서만 '
         '우연히 보인 패턴"을 걸러낼 수 없습니다. RQ1~RQ3 어디에도 쓰지 않은 791장으로 P1~P4를 다시 검정했습니다. MobileNet의 '
         f'TTA 격차 감소({eci(PT, family=HK, test="P1", backbone="mob")} pp)와 최악 방향에서 TTA가 낫다는 결과는 다시 '
         '나왔습니다. 하지만 E의 평균 recall 이득(P2)과 Inception의 TTA 격차 감소(P1)는 보정 후 유의하지 않았습니다. holdout도 '
         '같은 COCO val2017에서 나왔으므로, 전혀 다른 종류의 이미지에서도 같을지는 알 수 없습니다.'),
        ('Inception에서는 holdout 결과가 왜 달라졌나요?',
         f'holdout에서는 표준 복원의 방향 격차가 원래 작았고(ΔR {hd("inc", "A", "dR")} pp), TTA를 하면 반대쪽으로 조금 넘쳤습니다'
         f'(ΔR {hd("inc", "C", "dR")} pp). 0.5:0.5 평균은 원래 방향과 회전 방향의 치우침이 같은 크기로 반대일 때만 정확히 '
         '상쇄됩니다. 치우침이 작은 모델에서는 TTA로 얻을 것도 적고, 넘칠 위험도 있습니다. 비율을 보정용 데이터에서 정하는 '
         '방법은 후속 과제입니다.'),
    ]
    claim(txt(PT, 'verdict', family=PK, test='P3', backbone='mob') == '판단 보류', 'P3 mob hold')
    claim(txt(PT, 'verdict', family=PK, test='P4', backbone='mob') == 'C 우위', 'P4 mob C')
    claim(abs(rv(PT, 'lo', family=PK, test='P3', backbone='mob')) < 0.0025 and
          abs(rv(PT, 'hi', family=PK, test='P3', backbone='mob')) < 0.0025, 'P3 mob CI within +-0.25 pp')
    qa += [(q_, a_(w)) for q_, a_ in _qa_extra()]
    qa += [(q_, a_(w) if callable(a_) else a_) for q_, a_ in QA_EXTRA]
    for i, (q_, a_) in enumerate(qa, 1):
        w(f'**Q{i}. {q_}**  \nA. {a_}\n')


# ---------------------------------------------------------------------------------------- compound interpretation
def SV(bb, c, what, setting='psnr', ci=True, fmt='{:+.1f}'):
    k = dict(backbone=bb, setting=setting, contrast=c, what=what)
    return eci(SVC, fmt=fmt, **k) if ci else g(SVC, fmt=fmt, **k)


def SVv(bb, c, what, col='est', setting='psnr'):
    return rv(SVC, col, backbone=bb, setting=setting, contrast=c, what=what)


def CPv(bb, m, k, stat='recall', setting='psnr'):
    return rv(CP, backbone=bb, setting=setting, compound_type=k, method=m, stat=stat)


def interp11(w):
    PK = 'eval1000 주 검정 (Holm 10개)'
    for bb in BBS:
        claim(min(CPv(bb, '0', k) for k in CMP_TYPES) > D21v(bb, '0', 'macro'), 'compound blur-only recall > single')
        claim(SVv(bb, 'D − A', 'compound_minus_single', 'lo') > 0, 'D gains more on compound too')
        claim(SVv(bb, 'D − A', 'compound_minus_single') > 0.6 * SVv(bb, 'E − A', 'compound_minus_single'),
              'most of the extra gain also with D')
        claim(SVv(bb, 'F − A', 'compound_mean', 'lo') > 0, 'F > A on compound')
        claim(SVv(bb, 'E − A', 'compound_mean') > 3 * SVv(bb, 'E − A', 'single21_mean'), 'compound gain several times larger')
        claim(all(13 <= compound()[k]['L'] <= 15 for k in CMP_TYPES), 'step lengths 13-15 px')
        claim(SVv(bb, 'E − D', 'compound_mean') < 0.3 * SVv(bb, 'E − A', 'compound_mean'), 'E − D small vs E − A')
    claim(SVv('mob', 'E − D', 'compound_mean', 'lo') > 0 and SVv('inc', 'E − D', 'compound_mean', 'lo') < 0 <
          SVv('inc', 'E − D', 'compound_mean', 'hi'), 'E − D compound: mob CI > 0, inc includes 0')
    claim(SVv('mob', 'C − A', 'compound_mean', 'lo') > 0 and SVv('inc', 'C − A', 'compound_mean', 'lo') < 0 <
          SVv('inc', 'C − A', 'compound_mean', 'hi'), 'C − A compound: mob > 0, inc unclear')
    claim(CPv('mob', 'B', '90+45') > CPv('mob', 'A', '90+45') and CPv('mob', 'A', '0+45') > CPv('mob', 'B', '0+45'),
          'single-pass direction preference follows the vertical component')
    vp = lambda bb: raw(PT, q(family=PK, test='P5', backbone=bb), 'verdict')
    claim(vp('mob') == vp('inc') == '일치', 'P5 both match')
    cp = lambda bb, m, k: g(CP, backbone=bb, setting='psnr', compound_type=k, method=m, stat='recall')
    w('**결과 해석**\n')
    w(f'- **H5는 지지됐다.** E가 A보다 나은 정도가 단일 블러보다 복합 블러에서 더 컸다. "복합 − 단일"이 MobileNet '
      f'{eci(PT, fmt="{:+.2f}", family=PK, test="P5", backbone="mob")}, Inception '
      f'{eci(PT, fmt="{:+.2f}", family=PK, test="P5", backbone="inc")} pp이고, Holm 보정 후 두 백본 모두 일치다(18절). '
      f'복합 블러에서 E − A는 MobileNet {SV("mob", "E − A", "compound_mean")}, Inception '
      f'{SV("inc", "E − A", "compound_mean")} pp로, 단일 21 px보다 몇 배 크다.\n'
      f'- **하지만 그 이득의 대부분은 "회전"이 아니라 "두 번 복원"에서 나왔다.** 회전 없이 두 번 복원한 D도 복합 블러에서 '
      f'이득이 함께 커졌다(D − A의 복합 − 단일: MobileNet {SV("mob", "D − A", "compound_minus_single")}, Inception '
      f'{SV("inc", "D − A", "compound_minus_single")} pp). 복합 블러에서 E와 D를 직접 비교하면 MobileNet '
      f'{SV("mob", "E − D", "compound_mean", fmt="{:+.2f}")} pp(보정 전 CI는 0보다 큼), Inception '
      f'{SV("inc", "E − D", "compound_mean", fmt="{:+.2f}")} pp(CI가 0 포함)다. 회전의 추가 몫은 있더라도 작다. 이 비교는 사전 '
      '주 검정이 아니므로 탐색적 결과로만 본다.\n'
      f'- 순서를 바꾼 F도 복합 블러에서는 A보다 좋았다(F − A: MobileNet {SV("mob", "F − A", "compound_mean")}, Inception '
      f'{SV("inc", "F − A", "compound_mean")} pp). 단일 블러에서는 F가 A보다 나빴던 것과 대조된다. 블러가 한 방향이 아닐 때는 '
      '생성기를 한 번 더 통과시키는 것 자체가 도움이 된다고 해석할 수 있다.\n'
      f'- TTA(C)는 복합 블러에서 MobileNet은 조금 좋아졌고({SV("mob", "C − A", "compound_mean")} pp), Inception은 차이가 '
      f'불분명했다({SV("inc", "C − A", "compound_mean")} pp).\n'
      f'- **종류별로 보면 RQ3의 방향 편향이 그대로 보인다.** 수직 성분이 있는 90° + 45°에서는 MobileNet 회전 복원(B)이 '
      f'표준 복원(A)보다 높고({cp("mob", "B", "90+45")}% vs {cp("mob", "A", "90+45")}%), 수평 성분이 있는 0° + 45°에서는 '
      f'반대다({cp("mob", "A", "0+45")}% vs {cp("mob", "B", "0+45")}%).\n'
      f'- **같은 PSNR이어도 탐지 피해는 다르다.** 평균 PSNR을 단일 21 px와 맞췄는데도, 블러만 있을 때 복합 블러의 recall은 '
      f'{cp("mob", "0", "0+45")}~{cp("mob", "0", "0+90")}%로 단일 21 px({D21("mob", "0", "macro")}%)보다 높았다. 복합 블러의 '
      '단계 길이는 13~15 px로 단일 블러의 21 px보다 짧다(8절). 한 방향으로 길게 번지는 것보다 짧게 두 방향으로 번지는 것이 '
      '물체 윤곽을 덜 지운다는 설명이 가능하지만, 이 실험에서 확인하지는 않았다. RQ1의 결론(PSNR만으로는 탐지 피해를 설명할 '
      '수 없다)과 같은 방향이다. 그래서 "PSNR 맞춤"은 손상 수준을 완전히 같게 '
      '만든 것이 아니라는 점을 해석할 때 기억해야 한다.\n')


def conc6(w):
    w('**6. 복합 방향 블러에서 더 효과적인가?**  \n'
      f'**그렇다(H5 지지). 하지만 회전 덕분이라기보다 두 번 복원한 덕분이다.** PSNR을 맞춘 복합 블러에서 E − A는 MobileNet '
      f'{SV("mob", "E − A", "compound_mean")}, Inception {SV("inc", "E − A", "compound_mean")} pp로, 단일 블러보다 이득이 '
      f'컸다. 그런데 회전 없는 D도 거의 같은 만큼 좋아졌고(복합 블러 E − D: MobileNet '
      f'{SV("mob", "E − D", "compound_mean", fmt="{:+.2f}")}, Inception {SV("inc", "E − D", "compound_mean", fmt="{:+.2f}")} pp), '
      'F도 A보다 좋았다. 복합 블러에서는 "생성기를 한 번 더 통과시키는 것"이 효과의 대부분이다.\n')


def interp11_same(w):
    S = 'same'
    for bb in BBS:
        claim(max(CPv(bb, '0', k, setting=S) for k in CMP_TYPES) < min(CPv(bb, '0', k) for k in CMP_TYPES),
              'same-length blur-only recall lower than PSNR-matched')
        claim(SVv(bb, 'E − A', 'compound_mean', 'lo', S) > 0 and SVv(bb, 'D − A', 'compound_mean', 'lo', S) > 0 and
              SVv(bb, 'F − A', 'compound_mean', 'lo', S) > 0, 'E, D, F > A on same-length compound')
        claim(SVv(bb, 'E − D', 'compound_mean', 'lo', S) < 0 < SVv(bb, 'E − D', 'compound_mean', 'hi', S),
              'E − D includes 0 on same-length compound')
        claim(SVv(bb, 'E − A', 'compound_mean', setting=S) < 0.02, 'gains < 2 pp')
    claim(SVv('mob', 'C − A', 'compound_mean', 'lo', S) > 0 and SVv('inc', 'C − A', 'compound_mean', 'hi', S) < 0,
          'C: mob above A, inc below A (same length)')
    claim(CPv('mob', 'B', '90+45', setting=S) > CPv('mob', 'A', '90+45', setting=S) + 0.02, 'mob B >> A at 90+45 same')
    cp = lambda bb, m, k: g(CP, backbone=bb, setting=S, compound_type=k, method=m, stat='recall')
    w('**11-3 해석**\n')
    w(f'- 블러가 훨씬 강해서 블러만 있을 때의 recall이 {cp("mob", "0", "0+45")}~{cp("mob", "0", "0+90")}%로 PSNR 맞춤 설정보다 '
      '낮다. 복원 뒤 recall도 모든 방법에서 낮다.\n'
      f'- **방향은 PSNR 맞춤 설정과 같았다.** E − A는 MobileNet {SV("mob", "E − A", "compound_mean", S)}, Inception '
      f'{SV("inc", "E − A", "compound_mean", S)} pp이고, D − A도 {SV("mob", "D − A", "compound_mean", S)} / '
      f'{SV("inc", "D − A", "compound_mean", S)} pp로 비슷하다. E와 D의 차이는 두 백본 모두 CI가 0을 포함했다(MobileNet '
      f'{SV("mob", "E − D", "compound_mean", S, fmt="{:+.2f}")}, Inception {SV("inc", "E − D", "compound_mean", S, fmt="{:+.2f}")} '
      'pp). 이 설정에서도 이득의 대부분은 "두 번 복원"으로 설명된다. 순서를 바꾼 F도 A보다 높았다.\n'
      f'- TTA(C)는 백본에 따라 엇갈렸다. MobileNet은 A보다 높았고({SV("mob", "C − A", "compound_mean", S)} pp), Inception은 '
      f'오히려 낮았다({SV("inc", "C − A", "compound_mean", S, fmt="{:+.2f}")} pp).\n'
      f'- MobileNet의 90° + 45°에서는 회전 복원(B)이 A보다 크게 높았다({cp("mob", "B", "90+45")}% vs '
      f'{cp("mob", "A", "90+45")}%). 수직 성분이 있으면 회전 복원이 유리하다는 RQ3의 방향 편향이 여기서도 보인다.\n')


INTERP['i11'] = interp11
CONC_LATER[6] = conc6


# ---------------------------------------------------------------------------------------- Exp3 / H6 interpretation
def SHv(bb, m, col):
    return rv(SH, col, backbone=bb, method=m)


def H6v(cond, bb, m, col='est'):
    return rv(H6F, col, condition=cond, backbone=bb, method=m)


def interp15(w):
    h6 = N._df(H6F)
    n_match = int((h6.verdict == '일치').sum())
    claim(n_match == 1 and len(h6) == 12 and raw(H6F, q(condition='sharp', backbone='mob', method='D'), 'verdict') == '일치',
          'H6: only sharp mob D matches')
    claim(h6.lo.min() > -0.0065 and h6.hi.max() < 0.003, 'H6 CIs within about [-0.65, +0.3] pp')
    claim(H6v('11px', 'inc', 'E', 'lo') > 0 and H6v('11px', 'inc', 'F', 'hi') < 0 and
          H6v('11px', 'inc', 'F', 'p_holm') > 0.05, 'inc 11 px: E above A, F below A (uncorrected)')
    for bb in BBS:
        claim(max(abs(SHv(bb, m, 'd_vs_original_est')) for m in 'ABCDEF') < 0.005, 'all within 0.5 pp of original')
        claim(SHv(bb, 'A', 'd_vs_original_lo') < 0 < SHv(bb, 'A', 'd_vs_original_hi'), 'A vs original CI includes 0')
        claim(min(SHv(bb, m, 'lost_vs_original') for m in 'DEF') > 1.4 * SHv(bb, 'A', 'lost_vs_original'),
              'repeated passes lose more originally-detected objects')
        claim(all(SHv(bb, m, 'psnr') < SHv(bb, 'A', 'psnr') - 3 for m in 'DEF'), 'D/E/F PSNR > 3 dB below A')
        claim(all(SHv(bb, m, 'lpips') > 1.8 * SHv(bb, 'A', 'lpips') for m in 'DEF'), 'D/E/F LPIPS about 2x A or more')
        claim(all(SHv(bb, m, 'fp') < 1.04 * SHv(bb, m, 'fp_original') for m in 'ABCDEF'), 'FP increase < 4 %')
        claim(all(SHv(bb, 'C', 'psnr') > SHv(bb, m, 'psnr') for m in 'ABDEF'), 'C PSNR highest on sharp')
    gd = lambda bb, m, s_, col='est': rv(GD, col, backbone=bb, method=m, group=f'size:{s_}', stat='sharp_d_vs_A')
    claim(gd('mob', 'D', 'large', 'hi') < 0 and gd('mob', 'D', 'medium', 'hi') < 0 and
          gd('mob', 'D', 'small', 'lo') < 0 < gd('mob', 'D', 'small', 'hi'), 'mob D loss in medium/large, not small')
    sh = lambda bb, m, col, fmt='{:+.2f}', sc=100: g(SH, col, fmt, sc, backbone=bb, method=m)
    w('**결과 해석**\n')
    w(f'- **선명 원본에 복원을 걸어도 탐지는 거의 그대로였다.** 여섯 방법 모두 원본 대비 recall 변화가 0.5 pp 안이다'
      f'(가장 큰 값: MobileNet D {sh("mob", "D", "d_vs_original_est")} pp). 표준 복원(A)은 CI가 0을 포함했다(MobileNet '
      f'{eci(SH, "{:+.2f}", est="d_vs_original_est", lo="d_vs_original_lo", hi="d_vs_original_hi", backbone="mob", method="A")} pp). '
      f'FP 증가도 원본의 4% 미만이다.\n'
      f'- **하지만 이미지 자체는 두 번 복원할 때 더 많이 바뀌었다.** 선명 원본과 비교한 PSNR이 MobileNet A '
      f'{sh("mob", "A", "psnr", "{:.1f}", 1)} dB → D {sh("mob", "D", "psnr", "{:.1f}", 1)} dB, Inception A '
      f'{sh("inc", "A", "psnr", "{:.1f}", 1)} dB → D {sh("inc", "D", "psnr", "{:.1f}", 1)} dB로 내려갔다. LPIPS는 약 2배 이상이 '
      f'됐다(MobileNet A {sh("mob", "A", "lpips", "{:.3f}", 1)} → D {sh("mob", "D", "lpips", "{:.3f}", 1)}). 원본에서 찾았던 물체를 '
      f'놓친 수도 늘었다(MobileNet A {gi(SH, "lost_vs_original", backbone="mob", method="A")}개 → D '
      f'{gi(SH, "lost_vs_original", backbone="mob", method="D")}개). 새로 찾은 물체도 함께 늘어서(A '
      f'{gi(SH, "gained_vs_original", backbone="mob", method="A")}개 → D {gi(SH, "gained_vs_original", backbone="mob", method="D")}개) '
      '순손실은 작았다. 즉 반복 복원은 "탐지 결과를 더 많이 흔든다". 하지만 평균적으로는 거의 상쇄됐다.\n'
      f'- **H6은 부분 지지다(12칸 중 {n_match}칸).** MobileNet D의 선명 원본에서만 A보다 낮은 recall이 Holm 보정 후에도 '
      f'확인됐다({eci(H6F, "{:+.2f}", condition="sharp", backbone="mob", method="D")} pp, Holm p '
      f'{pv(H6F, "p_holm", condition="sharp", backbone="mob", method="D")}). 나머지 11칸은 판단 보류다. **판단 보류는 "부작용이 '
      '없다"는 뜻이 아니다.** 12칸의 CI는 모두 약 −0.6 ~ +0.3 pp 안에 있다. 이 자료로는 0.6 pp 정도의 작은 손실까지는 배제할 수 '
      '없지만, 그보다 큰 손실은 보이지 않았다.\n'
      f'- **약한 블러(11 px)에서는 엇갈린 결과도 있었다.** Inception E는 예측과 반대로 A보다 조금 높았다'
      f'({eci(H6F, "{:+.2f}", condition="11px", backbone="inc", method="E")} pp, 보정 전 CI가 0보다 큼). Inception F는 A보다 '
      f'낮았지만({eci(H6F, "{:+.2f}", condition="11px", backbone="inc", method="F")} pp) Holm 보정 후에는 유의하지 않았다. 같은 '
      '"두 번 복원"이라도 순서에 따라 결과가 달라질 수 있다는 뜻이다(H4와 같은 방향).\n'
      f'- **물체 크기별(탐색적):** MobileNet D의 손실은 작은 물체가 아니라 중간·큰 물체에서 보였다(large '
      f'{eci(GD, "{:+.2f}", backbone="mob", method="D", group="size:large", stat="sharp_d_vs_A")}, medium '
      f'{eci(GD, "{:+.2f}", backbone="mob", method="D", group="size:medium", stat="sharp_d_vs_A")} pp, 보정 전 CI). 작은 물체는 '
      'CI가 0을 포함했다. 크기별 비교는 사전 검정이 아니고 여러 번 비교했으므로 참고로만 본다.\n'
      f'- TTA(C)는 선명 원본에서도 PSNR이 가장 높았다(MobileNet {sh("mob", "C", "psnr", "{:.1f}", 1)} dB). 두 출력을 평균하면 '
      '원본과의 오차가 일부 상쇄되기 때문이다(평균의 MSE는 각 MSE의 평균보다 클 수 없다). 그런데 recall은 A와 거의 같았다.\n')


# ---------------------------------------------------------------------------------------- H7 interpretation
def interp16(w):
    h = N._df(H7F)
    n_opp, n_same = int(h.opposite.sum()), int(h.psnr_sig_recall_same.sum())
    opp = h[h.opposite]
    claim(raw(HY, "hypothesis=='H7'", 'verdict') == '지지' and n_opp >= 1, 'H7 supported')
    claim(set(opp.method) == {'C', 'D', 'E'}, 'opposite cases are C, D, E only')
    claim(((opp.method.isin(['D', 'E'])) == (opp.dpsnr < 0)).all() and ((opp.method == 'C') == (opp.dpsnr > 0)).all(),
          'D/E: PSNR down & recall up; C: PSNR up & recall down')
    claim((opp.family != 'sharp').all(), 'no opposite case on sharp originals')
    claim(n_same > 4 * n_opp, 'same-direction cases far more common')
    sp = lambda sub, x, y='drecall': rv(H7S, 'spearman_rho', subset=sub, x=x, y=y)
    claim(0.5 < sp('all', 'dpsnr') < 0.8 and 0.5 < sp('all', 'dssim') < 0.8 and -0.8 < sp('all', 'dlpips') < -0.5,
          'moderate-strong rank correlation overall')
    claim(sp('inc', 'dssim') > sp('mob', 'dssim') and sp('inc', 'dpsnr') > sp('mob', 'dpsnr'), 'inc correlation higher')
    dd = opp[opp.method.isin(['D', 'E'])]
    claim(dd.drecall.max() < 0.011 and dd.dpsnr.min() > -0.2, 'D/E opposite cases: small effects')
    for bb in BBS:
        claim(max('BCDEF', key=lambda m: D21v(bb, m, 'psnr_mean4')) == 'C' and
              max('ABCDEF', key=lambda m: D21v(bb, m, 'macro')) in ('D', 'E') and
              min(D21v(bb, 'D', 'psnr_mean4'), D21v(bb, 'E', 'psnr_mean4')) < D21v(bb, 'A', 'psnr_mean4'),
              '21 px: C best PSNR, D/E best recall with lower PSNR')
    k = lambda bb, c, m: dict(backbone=bb, condition=c, method=m)
    S = lambda sub, x, y='drecall': g(H7S, 'spearman_rho', '{:+.2f}', 1, subset=sub, x=x, y=y)
    w('**결과 해석**\n')
    w(f'- **H7은 지지됐다.** 90개 비교 중 {n_opp}개에서 PSNR 변화와 recall 변화가 반대 방향으로 유의했다. 사례는 두 종류다.\n'
      f'  - **두 번 복원(D, E): PSNR은 내려가고 recall은 올라감.** 예: MobileNet 단일 90°에서 E는 PSNR '
      f'{g(H7F, "dpsnr", "{:+.2f}", 1, **k("mob", "dir_a090_l21", "E"))} dB, recall '
      f'{g(H7F, "drecall", "{:+.2f}", 100, **k("mob", "dir_a090_l21", "E"))} pp. 변화량은 모두 작다(PSNR −0.2 dB 이내, recall '
      '+1.1 pp 이내).\n'
      f'  - **TTA(C): PSNR은 올라가고 recall은 내려감.** 예: MobileNet 복합 0° + 45°에서 PSNR '
      f'{g(H7F, "dpsnr", "{:+.2f}", 1, **k("mob", "cdir_a000+045_l14.83+14.83", "C"))} dB, recall '
      f'{g(H7F, "drecall", "{:+.2f}", 100, **k("mob", "cdir_a000+045_l14.83+14.83", "C"))} pp. 평균을 내면 PSNR은 오르기 쉽다'
      '(15절). 하지만 그것이 탐지에 필요한 윤곽까지 살린다는 보장은 없다. 왜 recall이 떨어졌는지는 이 실험으로 확인하지 '
      '않았다.\n'
      f'- **반대로 움직인 경우보다 같이 움직인 경우가 훨씬 많다.** PSNR 변화가 유의하고 recall도 같은 방향으로 유의한 비교가 '
      f'{n_same}개다. 순위 상관도 뚜렷하다(90개 전체 ρ: PSNR {S("all", "dpsnr")}, SSIM {S("all", "dssim")}, LPIPS '
      f'{S("all", "dlpips")}; LPIPS는 낮을수록 좋으므로 음수가 같은 방향이다). Inception에서 상관이 더 높았다(SSIM ρ '
      f'{S("inc", "dssim")} vs MobileNet {S("mob", "dssim")}).\n'
      '- **정리: 화질 지표는 탐지 성능과 대체로 같은 방향으로 움직인다. 하지만 비슷한 방법끼리 고를 때는 순서가 뒤집힐 수 '
      f'있다.** 21 px에서 PSNR이 가장 높은 방법은 C({D21("mob", "C", "psnr_mean4", "{:.2f}", 1)} dB, MobileNet)였지만, 평균 '
      f'recall이 가장 높은 방법은 PSNR이 더 낮은 D·E였다(10절). 방법 사이의 차이가 작을 때는 PSNR만 보고 탐지용 복원 방법을 '
      '고르면 틀릴 수 있다. 그러므로 탐지 성능을 직접 재야 한다. RQ1의 결론(PSNR만으로는 탐지 피해를 설명할 수 없다)과 같은 '
      '방향이다.\n'
      '- 선명 원본에서는 반대 사례가 없었다. 이 판정은 보정 전 CI로 낸 탐색적 결과이고, 90개 비교는 같은 이미지를 공유하므로 '
      '서로 독립이 아니다.\n')


def conc7(w):
    sh = lambda bb, m, col, fmt='{:.1f}', sc=1: g(SH, col, fmt, sc, backbone=bb, method=m)
    w('**7. GAN을 반복 적용하면 이미지가 손상되는가?**  \n'
      f'**화질 지표로는 더 많이 바뀌었지만, 탐지 손상은 작았다(H6 부분 지지).** 선명 원본에 두 번 복원하면 원본과의 PSNR이 '
      f'MobileNet A {sh("mob", "A", "psnr")} → D {sh("mob", "D", "psnr")} dB로 내려가고 LPIPS는 약 2배 이상이 된다. 원본에서 '
      'recall은 여섯 방법 모두 0.5 pp 안에서만 변했다. H6 12칸 중 MobileNet D의 선명 원본 1칸만 Holm 보정 후 유의한 손실이었다'
      f'({eci(H6F, "{:+.2f}", condition="sharp", backbone="mob", method="D")} pp). 나머지 11칸은 판단 보류이고, 손상이 없다는 '
      '뜻은 아니다. CI로 보면 0.6 pp 정도의 작은 손실은 배제할 수 없다. 원본에서 찾은 물체를 놓치는 수와 새로 찾는 수가 '
      '함께 늘었다. 그래서 반복 복원은 결과를 "더 흔든다"고 말하는 것이 정확하다.\n')


# ---------------------------------------------------------------------------------------- latency interpretation
CB = 'metrics/cost_benefit.csv'


def LSv(bb, m, col):
    return rv(LS, col, backbone=bb, method=m)


def CBv(bb, m, col):
    return rv(CB, col, backbone=bb, method=m)


def L(bb, m, col, fmt='{:.1f}'):
    return g(LS, col, fmt, 1, backbone=bb, method=m)


def interp17(w):
    two = 'CDEF'
    for bb in BBS:
        claim(all(1.5 * LSv(bb, 'A', 'pipeline_ms_mean') < LSv(bb, m, 'pipeline_ms_mean') < 2 * LSv(bb, 'A', 'pipeline_ms_mean')
                  for m in two), '2xG methods take 1.5-2x the time of A')
        claim(LSv(bb, 'D', 'pipeline_ms_mean') < min(LSv(bb, m, 'pipeline_ms_mean') for m in 'CEF'), 'D cheapest 2xG')
        claim(max(LSv(bb, m, 'peak_gen_mib') for m in 'ABCDEF') - min(LSv(bb, m, 'peak_gen_mib') for m in 'ABCDEF') < 1,
              'peak memory the same for all methods')
        claim(CBv(bb, 'D', 'dmacro_pp_per_10ms') >= max(CBv(bb, m, 'dmacro_pp_per_10ms') for m in 'CEF') - 1e-9 and
              CBv(bb, 'C', 'dmacro_pp_per_10ms') < CBv(bb, 'E', 'dmacro_pp_per_10ms'), 'D best recall gain per ms; C < E')
    claim(LSv('mob', 'A', 'gen_ms_mean') < 0.5 * LSv('mob', 'A', 'pipeline_ms_mean') and
          LSv('inc', 'A', 'gen_ms_mean') > 0.7 * LSv('inc', 'A', 'pipeline_ms_mean'), 'mob: pipeline overhead > generator')
    claim(LSv('mob', 'B', 'pipeline_ms_mean_increase_vs_A_pct') > 20 and LSv('inc', 'B', 'pipeline_ms_mean_increase_vs_A_pct') < 10,
          'rotation overhead: large for mob, small for inc')
    claim(LSv('mob', 'A', 'fps_e2e') >= 30 and all(LSv('mob', m, 'fps_e2e') < 30 for m in two) and
          all(LSv('inc', m, 'fps_e2e') < 30 for m in 'ABCDEF'), '30 FPS reference: only mob A end-to-end')
    claim(min('CDEF', key=lambda m: LSv('mob', m, 'fps_e2e')) == 'C' and max('CDEF', key=lambda m: LSv('mob', m, 'fps_e2e')) == 'D',
          'mob 2xG e2e FPS range is C..D')
    w('**결과 해석**\n')
    w(f'- **생성기를 두 번 부르는 방법(C, D, E, F)은 A보다 1.5~2배 오래 걸렸다.** MobileNet 복원 파이프라인 평균이 A '
      f'{L("mob", "A", "pipeline_ms_mean")} ms, C {L("mob", "C", "pipeline_ms_mean")} ms, D {L("mob", "D", "pipeline_ms_mean")} ms, '
      f'E {L("mob", "E", "pipeline_ms_mean")} ms다. Inception은 A {L("inc", "A", "pipeline_ms_mean")} ms, C '
      f'{L("inc", "C", "pipeline_ms_mean")} ms, E {L("inc", "E", "pipeline_ms_mean")} ms다. 최대 GPU 메모리는 모든 방법이 '
      f'같았다(MobileNet {L("mob", "A", "peak_gen_mib", "{:.0f}")} MiB, Inception {L("inc", "A", "peak_gen_mib", "{:.0f}")} MiB). '
      '생성기를 차례로 두 번 부르므로 동시에 메모리를 더 쓰지 않는다.\n'
      f'- **MobileNet은 생성기보다 그 바깥 처리가 더 오래 걸린다.** A에서 순수 생성기 시간은 {L("mob", "A", "gen_ms_mean")} ms로, '
      f'파이프라인 {L("mob", "A", "pipeline_ms_mean")} ms의 절반이 안 된다. 그래서 회전만 추가한 B도 A보다 '
      f'{L("mob", "B", "pipeline_ms_mean_increase_vs_A_pct", "{:.0f}")}% 느렸다(Inception은 '
      f'{L("inc", "B", "pipeline_ms_mean_increase_vs_A_pct", "{:.0f}")}%). 가벼운 모델일수록 회전·정규화·전송 같은 부가 처리의 '
      '비중이 커진다.\n'
      f'- **같은 두 번 호출이어도 D가 가장 빠르다**(회전이 없다). 평균 recall 이득을 추가 시간으로 나누면 MobileNet D '
      f'{g(CB, "dmacro_pp_per_10ms", "{:+.2f}", 1, backbone="mob", method="D")} pp / 10 ms, E '
      f'{g(CB, "dmacro_pp_per_10ms", "{:+.2f}", 1, backbone="mob", method="E")}, C '
      f'{g(CB, "dmacro_pp_per_10ms", "{:+.2f}", 1, backbone="mob", method="C")}로 D가 가장 효율적이다. 다만 이득의 절대 크기가 '
      '1 pp 미만이라 "효율"의 차이도 작다.\n'
      f'- **실시간 기준(참고).** 계획서에 미리 정한 기준은 없다. 영상에서 흔히 쓰는 30 FPS를 참고선으로 보면, YOLO까지 포함해 '
      f'30 FPS를 넘는 것은 MobileNet A({L("mob", "A", "fps_e2e")} FPS)뿐이었다. MobileNet의 두 번 호출 방법은 '
      f'{L("mob", "C", "fps_e2e")}~{L("mob", "D", "fps_e2e")} FPS, Inception은 A도 {L("inc", "A", "fps_e2e")} FPS였다. 이 값은 '
      'RTX 4090, 배치 1, COCO 크기 이미지 기준이다.\n'
      '- TTA(C)의 두 호출은 서로 독립이라 배치로 묶거나 동시에 돌릴 수 있다. 순차 방식(D, E, F)은 앞 결과가 필요해 그럴 수 없다. '
      '이번 측정은 모두 배치 1로 차례로 실행한 값이고, 배치로 묶은 C의 시간은 재지 않았다.\n')


def conc9(w):
    w('**9. 기존 Standard(A)를 대체할 가치가 있는 방법은?**  \n'
      f'**평균 성능만 보면 A를 대체할 만한 방법은 없다.** 가장 좋은 D·E도 21 px에서 평균 recall이 0.4 pp 안팎 높을 뿐이고'
      f'(MobileNet D {V21("mob", "D", "dMacro", "{:+.2f}")}, E {V21("mob", "E", "dMacro", "{:+.2f}")} pp), 시간은 1.6~1.9배다. '
      '목적에 따라 답이 달라진다.\n'
      f'- 블러 방향을 모르고, **가장 나쁜 방향의 성능**이 중요하면: MobileNet에서는 TTA(C)가 후보다. 최악 방향 recall이 '
      f'{V21("mob", "C", "dWorst")} pp 오르고 격차가 크게 준다. 대신 수평 블러 성능은 {V21("mob", "C", "dR0")} pp 떨어진다. '
      'Inception에서는 이득이 작고 holdout에서 확인되지 않았다.\n'
      f'- 복합 블러가 많은 환경이면: 두 번 복원(D 또는 E)이 1 pp 안팎 이득을 준다(PSNR 맞춤 복합 블러 E − A: MobileNet '
      f'{SV("mob", "E − A", "compound_mean", ci=False)}, D − A {SV("mob", "D − A", "compound_mean", ci=False)} pp). 회전(E)과 '
      '회전 없음(D)의 차이는 작았다(복합 블러 E − D: MobileNet '
      f'{SV("mob", "E − D", "compound_mean", fmt="{:+.2f}")} pp로 보정 전 CI는 0보다 컸지만 탐색적 비교, Inception '
      f'{SV("inc", "E − D", "compound_mean", fmt="{:+.2f}")} pp로 CI가 0 포함). 시간까지 생각하면 더 빠른 D가 합리적이다.\n'
      '- 블러 방향이 대부분 수평이거나 선명한 입력이 많으면: A를 그대로 쓰는 것이 낫다.\n')


def conc10(w):
    claim(LSv('inc', 'A', 'pipeline_ms_mean') > LSv('mob', 'D', 'pipeline_ms_mean') and
          D21v('inc', 'A', 'macro') > D21v('mob', 'D', 'macro') + 0.03, 'inc A slower but much better than mob D')
    for bb in BBS:
        claim(all(1.5 <= LSv(bb, m, 'pipeline_ms_mean') / LSv(bb, 'A', 'pipeline_ms_mean') <= 1.95 for m in 'DE'),
              'D/E 1.6-1.9x')
    w('**10. 성능과 처리 시간을 함께 보면 어떤 방법이 가장 합리적인가?**  \n'
      f'**대부분의 경우 A다.** MobileNet A는 YOLO까지 {L("mob", "A", "fps_e2e")} FPS로 가장 빠르다. 다른 방법은 1.5~2배의 '
      f'시간을 쓰고 평균 recall은 1 pp도 오르지 않는다. 추가 시간을 쓴다면 D가 같은 시간 대비 이득이 가장 크다(MobileNet D '
      f'{L("mob", "D", "pipeline_ms_mean")} ms vs A {L("mob", "A", "pipeline_ms_mean")} ms). 방향 균형이 목표라면 C가 유일하게 '
      '최악 방향을 크게 올리지만, 시간이 거의 2배이고 수평 성능을 내준다. 백본을 바꾸는 효과가 더 크다는 점도 기억할 만하다. '
      f'MobileNet + D({L("mob", "D", "pipeline_ms_mean")} ms)보다 Inception + A({L("inc", "A", "pipeline_ms_mean")} ms)가 느리지만, '
      f'평균 recall은 Inception A가 {D21("inc", "A", "macro")}%로 MobileNet D({D21("mob", "D", "macro")}%)보다 훨씬 높다.\n')


INTERP['i17'] = interp17
CONC_LATER[9] = conc9
CONC_LATER[10] = conc10


INTERP['i15'] = interp15


# ---------------------------------------------------------------------------------------- examples interpretation
def interp20(w):
    cs = pd.read_csv(os.path.join(RQ4, 'examples', 'cases.csv'))
    win = {1: 'C', 2: 'E', 3: 'E', 4: 'C', 5: 'A', 6: 'E', 7: 'A'}  # the method that detected in each rule
    conf = cs.apply(lambda r: r[f'{win[r.case]}_conf'], axis=1)
    iou = cs.apply(lambda r: r[f'{win[r.case]}_iou'], axis=1)
    n_all, n_low_conf = len(cs), int((conf < 0.4).sum())
    n_near = int(((conf < 0.4) | (iou < 0.6)).sum())
    claim(n_all == 21 and n_low_conf >= 14, 'most drawn cases near the confidence threshold')
    cc = lambda k: rv(EXC, 'n_candidates', case=k)
    claim(abs(cc(3) - cc(4)) < 0.1 * cc(4), 'C-only and E-only rescues are about equally common')
    claim(cc(1) > 2 * cc(2), 'A-miss rescued by C more often than by E')
    cnt = lambda k: gi(EXC, 'n_candidates', case=k)
    w('**결과 해석**\n')
    w(f'- **성공과 실패는 대부분 판정 경계 근처에서 갈렸다.** 무작위로 뽑은 {n_all}개 사례에서 "찾은 쪽"의 confidence가 '
      f'0.4 미만인 경우가 {n_low_conf}개였다(confidence 0.4 미만 또는 IoU 0.6 미만은 {n_near}개). 물체가 한쪽에서는 '
      '선명하고 다른 쪽에서는 완전히 사라지는 극적인 차이보다는, confidence 0.25와 IoU 0.5라는 기준선을 살짝 넘거나 못 '
      '넘는 차이가 많았다. 그래서 평균 recall의 작은 차이(1 pp 미만)가 "눈에 보이는 화질 차이"로 이어지지 않는 경우가 많다. '
      '21개는 적은 수이므로 경향을 보여 주는 예시로만 쓴다.\n'
      f'- **TTA와 순차 복원은 서로 다른 물체를 살린다.** "C는 놓치고 E는 찾음" 후보가 {cnt(3)}개, "C는 찾고 E는 놓침"이 '
      f'{cnt(4)}개로 비슷하다(물체 × 조건, 면적 32² 이상). 한 방법이 다른 방법의 성공을 모두 포함하지 않는다.\n'
      f'- "A는 놓치고 C는 찾음" 후보({cnt(1)}개)는 "A는 놓치고 E는 찾음"({cnt(2)}개)보다 두 배 넘게 많다. 하지만 TTA는 A가 찾던 '
      '물체를 잃는 경우도 그만큼 많다(13절). 그래서 평균 recall은 비슷하다.\n'
      '- **사례 1-1(90° 블러, MobileNet)을 눈으로 보면** A의 출력에 세로 줄무늬 모양의 흔적이 남아 있다. 첫 복원을 원래 방향으로 '
      '한 D·E에도 비슷한 흔적이 보이고, 첫 복원을 회전해서 한 B·F에서는 약하다. 첫 번째 복원의 방향이 결과를 정한다는 10절의 '
      '숫자와 같은 방향의 관찰이다. 하지만 사례 하나의 인상일 뿐이고, 왜 이런 흔적이 생기는지는 확인하지 않았다.\n'
      '- 사례 그림은 결과를 보기 전에 정한 규칙으로 무작위로 뽑았다. 발표에서 예시로 쓸 때는 "고른 사례가 아니라 무작위 '
      '사례"라고 말하는 것이 정확하다.\n')


INTERP['i20'] = interp20
INTERP['i16'] = interp16
CONC_LATER[7] = conc7


# ======================================================================================== main
def exists(f):
    return os.path.exists(os.path.join(RQ4, f))


def nrows(f):
    """rows of a result CSV; 0 if it does not exist yet or is empty (experiment still running)"""
    try:
        return len(N._df(f))
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return 0


def main():
    for v in (0.5, 0.25, 0.001, 0.7, 0.01, 0.05, 0.8, 1.25):
        N.const(v)
    runs = []
    for ds, sub in (('eval', 'predictions'), ('holdout', 'holdout/predictions')):
        p = os.path.join(RQ4, sub, 'logs', 'run_log.csv')
        if os.path.exists(p):
            x = pd.read_csv(p)
            x['dataset'] = ds
            runs.append(x)
    lg = pd.concat(runs, ignore_index=True) if runs else pd.DataFrame()
    planned = {'T1': 32, 'T2': 37, 'T3': 52, 'T4': 80, 'T5': 12, 'T6': 52}
    tier_ko = {'T1': 'eval1000 21 px 핵심(A~F, 블러만)', 'T2': '독립 holdout(21 px + 선명 원본)',
               'T3': '복합 블러(PSNR 맞춤)', 'T4': '11·31 px', 'T5': '선명 원본(Exp3)', 'T6': '복합 블러(같은 길이)'}
    status = []
    for t, n in planned.items():
        done = int(lg[(lg.tier == t) & (lg.exit_code == 0)].n_conditions.sum()) if len(lg) else 0
        status.append([f'{t} {tier_ko[t]}', f'{done}/{n} run 새로 실행' + (' (완료)' if done == n else ' (미완료)')])
    status.append(['재사용(RQ1·RQ3, 재현 확인 후)', f'{len(pd.read_csv(os.path.join(RQ4, "predictions", "reuse_map.csv")))} run'])
    status.append(['처리 시간 측정', '완료' if exists(LS) else '미실행'])
    status.append(['정성 사례', '완료' if exists('examples/cases.csv') else '미실행'])
    env = json.load(open(os.path.join(RQ4, LENV))) if exists(LENV) else dict(gpu='NVIDIA GeForce RTX 4090', torch='-',
                                                                             cuda='-', cudnn='-')
    cal = json.load(open(os.path.join(RQ4, 'calibration', 'compound_calibration.json')))
    cal_rows = []
    for k in CMP_TYPES:
        c = compound()[k]
        # values from calibration/compound_calibration.json (fixed before the main run); registered as constants
        cal_rows.append([CMP_KO[k], f'{N.const(c["L"], "{:.2f}")} + {N.const(c["L"], "{:.2f}")}',
                         N.const(c['diff_db'], '{:+.4f}'), N.const(c['calib_psnr_same'], '{:.2f}')])
    w_target = N.const(cal['target_mean_psnr'], '{:.2f}')

    have_hold = (N._df(PT).family.str.startswith('holdout')).sum() == 8
    dm_ = N._df(DM)
    have_len = all(len(dm_.query(f"dataset=='eval' and length=={L} and population=='all' and backbone=='{bb}' and "
                                 f"method=='{m}' and stat=='macro'")) == 1 for L in (11, 31) for bb in BBS for m in M_ALL)
    have_cmp = nrows(CP) > 0 and nrows(SVC) > 0
    have_sharp = nrows(SH) == 12

    out = []
    w = out.append
    sec_head(w, status)
    sec1(w)
    sec2(w)
    sec3(w)
    sec4_6(w)
    sec7(w, env)
    sec8(w, cal_rows, w_target)
    sec9(w)
    sec10(w, have_len)
    if have_cmp:
        sec11(w, INTERP['i11'])
    else:
        w('## 11. 복합 방향 블러 실험 결과 (Exp2)\n\n복합 블러 실험이 아직 끝나지 않았다.\n')
    sec12(w)
    sec13(w)
    sec14(w, have_hold)
    if have_sharp:
        sec15(w, INTERP['i15'])
    else:
        w('## 15. 과복원 및 부작용 분석 (Exp3, H6)\n\n선명 원본 실험이 아직 끝나지 않았다.\n')
    if nrows(H7F) == 90:
        sec16(w, INTERP['i16'])
    else:
        w('## 16. 화질 지표와 탐지 성능의 관계 (H7)\n\n비교 90개가 아직 다 모이지 않았다.\n')
    if exists(LS) and exists('metrics/cost_benefit.csv'):
        sec17(w, env, INTERP['i17'])
    else:
        w('## 17. 연산 비용 및 실시간 활용 가능성\n\n처리 시간 측정 전이다.\n')
    sec18(w)
    sec19(w)
    sec20(w, INTERP['i20'])
    sec21(w)
    sec22(w)
    sec23(w)
    sec24(w)
    sec25(w)
    sec26(w)
    md = '\n'.join(out)
    open(os.path.join(RQ4, 'RQ4_RESULTS.md'), 'w').write(md)
    N.save(os.path.join(RQ4, 'RQ4_numbers.json'))
    print('wrote RQ4_RESULTS.md', len(md), 'chars,', len(N.items), 'numbers')


if __name__ == '__main__':
    main()
