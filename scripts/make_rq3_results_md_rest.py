"""Sections 9-15 and appendices of RQ3_RESULTS.md (called from make_rq3_results_md.py with that module as M, so
every number goes through the same Numbers registry M.N)."""
import os

import pandas as pd

L0 = 21


def rest(M, pipe, ai_done, have_models):
    N, g, n, est_ci, con, q, table = M.N, M.g, M.n, M.est_ci, M.con, M.q, M.table
    OUT = M.OUT
    S = []
    w = S.append
    PRIM, GAP, CON, MDIFF, FLIP = M.PRIM, M.GAP, M.CON, M.MDIFF, M.FLIP
    VERD = M.VERD
    ROT = 'diagnostic_rot90/rot_diag_summary.csv'
    have_rot = os.path.exists(os.path.join(OUT, ROT))

    def prim(pid, col='estimate', fmt='{:+.1f}', scale=100):
        return N.get(PRIM, q(id=pid), col, fmt, scale)

    def prim_ci(pid, fmt='{:+.1f}', scale=100):
        return f'{prim(pid, "estimate", fmt, scale)} [{prim(pid, "ci_lo", fmt, scale)}, {prim(pid, "ci_hi", fmt, scale)}]'

    def prim_v(pid):
        return N.get(PRIM, q(id=pid), 'verdict', mapping=VERD)

    def prim_p(pid):
        t = N.get(PRIM, q(id=pid), 'p_holm', 'p3', 1)
        return t if t.startswith('<') else '= ' + t

    def gap(grp, m, col='dR', L=L0, pop='all_gt', grouping='ar_group'):
        return g(GAP, col, '{:+.1f}', 100, population=pop, grouping=grouping, group=grp, method=m, blur_length=L)

    fl = pd.read_csv(os.path.join(OUT, FLIP))
    fl_d = fl[(fl.population == 'sharp_detected') & (fl.method == 'none') & (fl.blur_length == L0)].sort_values(
        'n_pairs', ascending=False)

    # ------------------------------------------------------------------ 9
    w('## 9. 가설별 검증 결과\n')
    w('판정은 95% CI 기준이다(7절). "일치/반대"는 효과의 방향이 확실하다는 뜻이지 효과가 크다는 뜻이 아니다. 크기는 pp(퍼센트 '
      '포인트)로 함께 적는다. 주 검정의 p값은 Holm 보정 값이다.\n')
    rows = [
        ['H1 짧은 축 방향 블러가 더 해롭다', f'P1: 블러 21 px의 I = {prim_ci("P1")} pp, Holm p {prim_p("P1")}',
         prim_v('P1'),
         f'블러 입력에서 극가로형 ΔR {gap("extreme_horizontal", "none")} pp, 극세로형 {gap("extreme_vertical", "none")} pp. '
         '방향은 가설대로지만 크기는 수 pp이고, 세로형 쪽 효과는 가로형보다 작다.'],
        ['H2 AR이 극단적일수록 격차가 크다', f'P2: GLM v90×log2AR = {prim_ci("P2", "{:+.3f}", 1)}, Holm p {prim_p("P2")}',
         prim_v('P2'), '연속 AR로 본 상호작용은 가설 방향. 그룹 비교(EV vs V, EH vs H)는 8-3절 표 참고(대부분 CI가 0 포함).'],
        ['H3 디블러링이 형태별 격차를 줄인다',
         f'P3: |I|블러 − |I|복원 = MobileNet {prim_ci("P3_v2_mobilenet")}, Inception {prim_ci("P3_v2_inception")} pp',
         f'MobileNet {prim_v("P3_v2_mobilenet")}, Inception {prim_v("P3_v2_inception")}',
         f'복원 뒤 전체 객체의 ΔR이 블러 {gap("all", "none", grouping="overall")} → MobileNet '
         f'{gap("all", "v2_mobilenet", grouping="overall")}, Inception {gap("all", "v2_inception", grouping="overall")} pp. '
         '복원이 recall을 크게 올리지만 수평 블러를 더 잘 고쳐서 방향 격차는 오히려 커진다.'],
        ['H4 같은 클래스에서 형태가 바뀌면 취약 방향도 바뀐다',
         f'{"·".join(fl_d.category)}의 크기 매칭 비교(블러 입력, 21 px, 8-6절)',
         '; '.join(f'{lab}: {", ".join(fl_d[fl_d.verdict == v].category) or "없음"}'
                   for v, lab in (('consistent', '일치'), ('opposite', '반대'), ('inconclusive', '판단 보류'))),
         f'쌍이 {fl_d.n_pairs.min()}~{fl_d.n_pairs.max()}개라 CI가 넓다. 클래스별 결과가 엇갈리면 H4를 확정할 수 없다.'],
    ]
    if have_models:
        kba = dict(population='sharp_detected', method='none', model_a='B_rbl', model_b='A_abs_length')
        ba = pd.read_csv(os.path.join(OUT, MDIFF)).query(q(**kba)).iloc[0]
        ba_v = VERD['consistent' if ba.ci_hi < 0 else ('opposite' if ba.ci_lo > 0 else 'inconclusive')]
        rows.append(['H5 상대 블러 길이가 절대 길이보다 실패를 더 잘 설명한다',
                     f'원문 비교(탐색적): log loss(RBL) − log loss(절대 L) = '
                     f'{M.est_ci(MDIFF, "logloss_a_minus_b", "ci_lo", "ci_hi", "{:+.4f}", 1, **kba)}. '
                     f'사전에 정한 주 검정 P4(방향 성분): log loss(RBL) − log loss(L/√(WH)) = {prim_ci("P4", "{:+.4f}", 1)}, '
                     f'Holm p {prim_p("P4")}',
                     f'상대 vs 절대 길이: {ba_v}; 방향 투영(P4): {prim_v("P4")}',
                     '크기로 정규화한 상대 길이는 절대 길이보다 확실히 잘 설명한다(H5 원문은 지지). 그러나 H5의 주 검정으로 미리 '
                     '정한 P4에서는 블러 방향으로 투영한 RBL이 방향 없는 L/√(WH)보다 나빴다. 즉 우위는 크기 정규화에서 나오고, '
                     '방향 투영은 지지되지 않았다(10-4절).'])
    w(table(['가설', '핵심 근거', '판정', '해석'], rows) + '\n')

    # ------------------------------------------------------------------ 10 (filled in rest_results)
    S += rest_results(M, have_models, have_rot, ROT)

    # ------------------------------------------------------------------ 12
    w('## 12. 연구의 한계\n')
    w('- **박스 종횡비는 물체의 실제 방향·자세가 아니다.** 가로형 사람 박스는 대부분 누운 사람이 아니라 앉음, 잘림, 가림, 근접 '
      '촬영이었다. 박스 AR은 "이미지 평면에서 물체가 차지하는 모양"까지만 말해 준다.\n'
      '- **교란 변수.** 형태는 크기·클래스·촬영 시점과 얽혀 있다. 같은 객체의 0° vs 90° 쌍 비교, 크기 층별 분석, 크기·클래스 '
      '통제 GLM, 같은 클래스 안 크기 매칭으로 줄였지만, 배경 구조(수평선, 건물의 수직선)나 가림처럼 측정하지 않은 요인은 남는다. '
      '45° vs 135° 대조군이 0에서 조금 벗어난 것(10절)이 그 흔적일 수 있다.\n'
      '- **합성 블러.** 한 이미지 전체에 같은 선형 커널을 적용했다. 실제 흔들림은 곡선 궤적, 깊이에 따라 다른 블러, 물체만 움직이는 '
      '블러가 섞인다. 결과는 "카메라가 한 방향으로 일정하게 움직인 경우"에 대한 것이다.\n'
      '- **모델 하나씩.** 탐지기는 YOLO11n 하나, 복원은 DeblurGAN-v2 두 백본뿐이다. 복원기의 방향 편향은 이 가중치에 대한 관찰이다.\n'
      '- **각도와 길이가 몇 개뿐.** 4방향 × 3길이. 대각선 커널은 서브픽셀 보간으로 약간 더 퍼져서 축 방향과 직접 비교하지 않았다.\n'
      '- **표본 크기.** 극가로형, 클래스 내 형태 반전, 일부 RBL 구간은 표본이 작아 CI가 넓다. 많은 셀을 비교했으므로 보정하지 않은 '
      '셀 단위 판정 중 일부는 우연일 수 있다(주 검정 4개만 사전 고정 + Holm).\n'
      '- **탐지 기준 하나.** 객체 탐지 여부는 conf 0.25, IoU 0.5 고정 기준이다. 다른 기준에서는 숫자가 달라질 수 있다'
      '(공식 mAP는 별도로 보고).\n'
      '- **사후 분석.** 회전 진단 실험(10절)은 결과를 본 뒤 추가했다. 설명을 좁히는 용도이고 가설 검정에 넣지 않았다.\n')

    # ------------------------------------------------------------------ 13
    w('## 13. 향후 AI 생성 데이터 추가 실험 계획\n')
    cand = pd.read_csv(os.path.join(OUT, 'ai_image_candidates', 'candidates.csv'))
    cnt = cand.groupby('class').size()
    w(f'**현재 상태: AI 이미지는 아직 없다. 결과도 없다.** 준비한 것은 아래와 같다(`experiments/rq3/ai_image_candidates/`).\n')
    w(f'- 후보: person {int(cnt.get("person", 0))}장, bus {int(cnt.get("bus", 0))}장(정면·비스듬 → 측면, 측면 → 정면 각각 절반), '
      f'bottle {int(cnt.get("bottle", 0))}장. 선정 규칙: 선명 이미지에서 탐지되고, 박스 두 변 ≥ 64 px, 이미지 경계에 닿지 않고, '
      '같은 클래스의 다른 객체보다 2배 이상 큰 객체가 있는 이미지를 면적 순으로. bottle은 규칙을 통과한 이미지가 이것뿐이다.\n'
      '- 원본 PNG와 편집 대상 표시 이미지(`source/<class>/`), 원본 COCO 주석(`annotations/source_annotations.json`), '
      '편집 프롬프트(영어·한국어, `prompts.md`, `prompts.csv`), 빈 결과 폴더(`edited/<class>/`).\n'
      '- GT 입력: COCO 형식 템플릿(`annotations/ai_annotations_template.json`; 생성 도구·버전·프롬프트·seed 기록 칸 포함), '
      '박스 그리기·검사 도구 `scripts/rq3_ai_annotate.py`(draw는 화면이 필요해서 이 서버에서는 실행해 보지 못했다. check는 실행 확인).\n'
      '- 실행: `scripts/rq3_ai_run.py`가 같은 블러·복원·탐지·매칭을 그대로 적용하고 결과를 `experiments/rq3/ai_images/ai/`에만 저장한다'
      '(COCO 결과와 섞지 않음).\n')
    if pipe:
        w(f'- **파이프라인 시험**: 편집하지 않은 후보 원본으로 같은 스크립트를 돌려, 객체 판정이 본 실험과 같은지 확인했다: '
          f'{pipe["rows_equal"]}/{pipe["rows_compared"]}행 일치, 선명 판정 {pipe["sharp_equal"]}/{pipe["sharp_rows"]} 일치 '
          f'(`ai_images/pipeline_test/pipeline_check.json`). → {"통과" if pipe["all_equal"] else "**불일치, 확인 필요**"}\n')
    w('**실험 절차(이미지가 생기면).** ① 후보마다 편집본 1~3장 생성, 생성 정보 기록 ② 편집본에 GT를 새로 그림(편집으로 물체 '
      '위치·크기가 바뀜; 보이는 다른 COCO 물체도 모두) ③ 편집본 sharp에서 탐지되지 않으면 비교에서 제외 ④ 원본(세로형) vs 편집본'
      '(가로형)의 ΔR을 같은 물체 단위로 비교 ⑤ 표본이 클래스당 10장 이하이므로 사례 연구로만 보고. AI 편집은 질감·조명도 바꿀 수 '
      '있으므로 편집본 sharp recall과 PSNR(편집본 기준)도 함께 기록한다.\n')

    # ------------------------------------------------------------------ 14, 15 (filled in rest_results2)
    S += rest_results2(M, have_models, have_rot, ROT)

    # ------------------------------------------------------------------ appendices
    S += appendix(M)
    return S


def rest_results(M, have_models, have_rot, ROT):
    """Sections 10 and 11 (result-dependent text)."""
    N, g, n, est_ci, con, q, table = M.N, M.g, M.n, M.est_ci, M.con, M.q, M.table
    GAP, CM, MDIFF, GLM3 = M.GAP, M.CM, M.MDIFF, 'statistics/glm_threeway_restoration.csv'
    CON, FLIP, L0_, OUT = M.CON, M.FLIP, L0, M.OUT
    _fl = pd.read_csv(os.path.join(OUT, FLIP))
    _fl = _fl[(_fl.population == 'sharp_detected') & (_fl.method == 'none') & (_fl.blur_length == L0_)]
    fl_n = (int(_fl.n_pairs.min()), int(_fl.n_pairs.max()))
    S = []
    w = S.append

    def gp(grp, m, L=L0, grouping='ar_group', col='dR', pop='all_gt'):
        return g(GAP, col, '{:+.1f}' if col == 'dR' else '{:.1f}', 100, population=pop, grouping=grouping, group=grp,
                 method=m, blur_length=L)

    def cm(m, a, col, fmt='{:.2f}', L=L0):
        return g(CM, col, fmt, 1, model_tag=m, condition=f'dir_a{a:03d}_l{L}')

    def t3(term, L=L0):
        kk = dict(population='all_gt', blur_length=L, term=term)
        return est_ci(GLM3, 'coef', 'ci_lo', 'ci_hi', '{:+.3f}', 1, **kk)

    TV_M = "v90:C(method, Treatment('none'))[T.v2_mobilenet]"
    TV_I = "v90:C(method, Treatment('none'))[T.v2_inception]"
    TA_M = "v90:log2ar:C(method, Treatment('none'))[T.v2_mobilenet]"
    TA_I = "v90:log2ar:C(method, Treatment('none'))[T.v2_inception]"
    w('## 10. 예상과 달랐던 결과 및 해석\n')
    w('### 10-1. 디블러링이 방향 격차를 줄이지 않고 키웠다 (H3과 반대)\n')
    w(f'- 블러만 있을 때 전체 객체의 ΔR은 {gp("all", "none", grouping="overall")} pp로 0에 가깝다. 공식 mAP50-95도 0° '
      f'{cm("none", 0, "map50_95", "{:.4f}")}, 90° {cm("none", 90, "map50_95", "{:.4f}")}로 같다. 즉 블러 자체는 평균적으로 '
      '방향을 가리지 않는다.\n'
      f'- 복원하면 ΔR이 MobileNet {gp("all", "v2_mobilenet", grouping="overall")}, Inception '
      f'{gp("all", "v2_inception", grouping="overall")} pp가 된다. 수평 블러는 잘 고치고 수직 블러는 덜 고친다. 정사각형에 '
      f'가까운 박스에서도 MobileNet ΔR이 {gp("square", "v2_mobilenet")} pp라서, 이것은 물체 형태가 아니라 **복원 모델 쪽의 '
      '방향 편향**으로 보인다.\n'
      '- 형태와 복원을 한 모형에 넣은 GLM(21 px, 0°·90°, 크기·클래스 통제)에서도 같은 모습이다. 복원이 더하는 "90° 전체 '
      f'불이익"(v90 × 방법)은 MobileNet {t3(TV_M)}, Inception '
      f'{t3(TV_I)}로 뚜렷하다. 반면 형태 × 방향 기울기를 바꾸는 항'
      f'(v90 × log2AR × 방법)은 MobileNet {t3(TA_M)}, Inception '
      f'{t3(TA_I)}로 0 근처다. 정리하면, 로그 오즈 척도에서 복원은 '
      '90° 불이익을 **형태와 상관없이 더하고**(방향 편향) 형태에 따른 기울기는 거의 바꾸지 않는다. 그런데 pp로 그린 Fig 4에서는 '
      '복원 뒤 곡선이 위로 올라가면서 기울기도 가팔라 보인다. 로그 오즈에서 기울기가 같아도, 복원 뒤에는 recall이 '
      '블러만 있을 때(10%대)보다 중간 수준(20~30%대)으로 올라와 같은 기울기가 pp로는 더 큰 차이가 된다. 그래서 pp로 잰 형태별 격차 |I|는 줄지 않고 '
      '오히려 커졌다.\n')
    if have_rot:
        def rt(variant, col, restorer, fmt='{:.1f}'):
            return g(ROT, col, fmt, 100, population='all_gt', group='all', restorer=restorer, variant=variant)
        w('- **사후 진단(회전 복원).** 이 편향이 복원 모델 때문인지 확인하려고, 블러 이미지를 90° 돌려 DeblurGAN에 넣고 출력을 '
          '되돌린 뒤 탐지했다(`scripts/rq3_rot_diag.py`; 네트워크 입장에서는 90° 블러가 0° 블러가 된다). 결과를 본 뒤 정한 '
          '실험이므로 가설 검정에는 넣지 않는다.\n')
        rows = []
        for t in ('v2_mobilenet', 'v2_inception'):
            for v, lab in (('normal', '그대로 복원'), ('rotated', '90° 돌려 복원')):
                rows.append([M.M_NAME[t], lab, rt(v, 'R_0', t), rt(v, 'R_90', t), rt(v, 'R_45', t), rt(v, 'R_135', t),
                             f'{rt(v, "dR", t, "{:+.1f}")} [{rt(v, "dR_ci_lo", t, "{:+.1f}")}, '
                             f'{rt(v, "dR_ci_hi", t, "{:+.1f}")}]'])
        w(table(['복원', '입력 방향 처리', 'R 0° 블러', 'R 90° 블러', 'R 45°', 'R 135°', 'ΔR = 0° − 90° [95% CI]'], rows)
          + '\n')
        w(f'  돌려서 복원하면 ΔR의 부호가 뒤집힌다(MobileNet {rt("normal", "dR", "v2_mobilenet", "{:+.1f}")} → '
          f'{rt("rotated", "dR", "v2_mobilenet", "{:+.1f}")} pp). 90° 블러를 돌려 복원한 recall과 0° 블러를 그대로 복원한 '
          f'recall의 차이는 MobileNet {rt("R90rot_minus_R0normal", "dR", "v2_mobilenet", "{:+.1f}")} '
          f'[{rt("R90rot_minus_R0normal", "dR_ci_lo", "v2_mobilenet", "{:+.1f}")}, '
          f'{rt("R90rot_minus_R0normal", "dR_ci_hi", "v2_mobilenet", "{:+.1f}")}], Inception '
          f'{rt("R90rot_minus_R0normal", "dR", "v2_inception", "{:+.1f}")} '
          f'[{rt("R90rot_minus_R0normal", "dR_ci_lo", "v2_inception", "{:+.1f}")}, '
          f'{rt("R90rot_minus_R0normal", "dR_ci_hi", "v2_inception", "{:+.1f}")}] pp다. 즉 **네트워크가 보는 블러 방향**이 '
          '결과를 좌우하고, 이 가중치는 수평 블러를 더 잘 복원한다. 왜 그런지(학습 데이터의 흔들림 방향 분포 등)는 이 실험으로 '
          '확인하지 않았다(가설). 실용적으로는 "수직 흔들림이 예상되면 이미지를 돌려서 복원"하는 간단한 우회가 가능하다는 뜻이다.\n')
    else:
        w('- 회전 복원 진단: **미완료**.\n')
    w('### 10-2. 화질 지표로는 이 방향 편향이 잘 보이지 않는다\n')
    w(f'- 21 px MobileNet 복원 PSNR은 0° {cm("v2_mobilenet", 0, "psnr")}, 45° {cm("v2_mobilenet", 45, "psnr")}, 90° '
      f'{cm("v2_mobilenet", 90, "psnr")}, 135° {cm("v2_mobilenet", 135, "psnr")} dB로 90°만 특별히 나쁘지 않다. 그런데 '
      f'mAP50-95는 0° {cm("v2_mobilenet", 0, "map50_95", "{:.3f}")}, 45° {cm("v2_mobilenet", 45, "map50_95", "{:.3f}")}, '
      f'90° {cm("v2_mobilenet", 90, "map50_95", "{:.3f}")}, 135° {cm("v2_mobilenet", 135, "map50_95", "{:.3f}")}로 '
      '90°만 크게 낮다. 질문 1의 결론(PSNR이 같아도 탐지는 다를 수 있다)이 방향에서도 다시 나타났다.\n')
    w('### 10-3. 블러만 있을 때 형태 효과는 있지만 작고, 가로형 쪽이 더 뚜렷하다\n')
    _c = pd.read_csv(os.path.join(OUT, CON))
    _c = _c[(_c.test == 'I_interaction') & (_c.population == 'all_gt') & (_c.size_stratum != 'all')]
    n_size, n_size_c = len(_c), int((_c.verdict == 'consistent').sum())
    n_size_i, n_size_o = int((_c.verdict == 'inconclusive').sum()), int((_c.verdict == 'opposite').sum())
    w(f'- 21 px에서 극가로형 ΔR {gp("extreme_horizontal", "none")} pp, 가로형 {gp("horizontal", "none")} pp(수직 블러가 '
      f'더 해로움)인 반면, 극세로형 {gp("extreme_vertical", "none")} pp, 세로형 {gp("vertical", "none")} pp(수평 블러가 '
      '조금 더 해로움)로 세로형 쪽 효과가 작다. 31 px에서는 세로형 쪽 차이가 CI 안에서 0과 구별되지 않는다(8-3절). 이 길이에서는 '
      '모든 형태 그룹의 recall이 한 자릿수로 떨어져 차이를 보기 어려워진 영향일 수 있다.\n'
      f'- 크기 층(small·medium·large) × 길이 3개 × 방법 3개, 전체 GT의 {n_size}칸에서 상호작용 I의 판정은 일치 '
      f'{n_size_c}칸, 판단 보류 {n_size_i}칸, 반대 {n_size_o}칸이다. person만 따로 본 GLM도 같은 방향이다(8-3절). 따라서 이 '
      '효과가 단순히 크기나 클래스의 차이 때문이라고 보기는 어렵다. 다만 측정하지 않은 장면 요인은 남는다(12절).\n')
    if have_models:
        def md(a, b, col='logloss_a_minus_b', fmt='{:+.4f}', m='none'):
            return g(MDIFF, col, fmt, 1, population='sharp_detected', method=m, model_a=a, model_b=b)
        w('### 10-4. RBL은 절대 길이보다 훨씬 좋지만, 방향을 넣은 RBL은 방향을 뺀 상대 길이보다 나빴다 (H5의 방향 해석과 반대)\n')
        w(f'- 블러 입력에서 log loss 차이: RBL − 절대 L = {md("B_rbl", "A_abs_length")}(RBL이 좋음). 그러나 RBL − L/√(WH) = '
          f'{md("B_rbl", "B_iso_rel_length_no_direction")}(방향 없는 쪽이 좋음), RBL에 L/√(WH)를 더해도 차이 '
          f'{md("B3_rbl_plus_iso", "B_iso_rel_length_no_direction")}(사실상 0).\n'
          f'- 큰 모형 C에서 방향 × AR 항을 빼면 log loss가 {md("C_full", "C_noint_full_without_direction_x_AR")}만큼 달라진다. '
          'CI는 0을 포함하지 않지만 크기가 매우 작다. **방향 정보는 실패 예측에 아주 조금만 기여한다.**\n'
          '- Fig 6에서 보듯 방향 없는 상대 길이로 x축을 그리면 네 방향 곡선이 거의 겹치는데, RBL로 그리면 0°·90° 곡선이 '
          '대각선 곡선에서 벌어진다. 같은 RBL 값에서 0°·90° 블러가 대각선보다 더 많이 실패하는 구간이 보인다. 축 방향 블러에서 '
          'RBL은 긴 축을 따라 번지는 경우(예: 세로형 물체의 수직 블러 L/H)를 아주 작게 잡는데, 실제로는 그만큼 덜 해롭지 '
          '않다는 뜻으로 해석된다. 즉 RBL 공식은 **방향의 영향을 실제보다 과장**한다(그림에서 읽은 해석이며 따로 검정하지 않았다). 상대 길이(크기 정규화)라는 아이디어는 맞고, '
          '방향 투영 부분은 이 데이터에서 지지되지 않았다.\n'
          f'- 참고: 상대 길이 하나보다 L과 면적을 따로 넣은 모형이 더 좋다(RBL+면적 − L+면적 = '
          f'{md("B2_rbl_plus_area", "A2_abs_length_plus_area")}). 비율 하나로 줄이면 정보가 조금 사라진다.\n')
    w('### 10-5. 45° − 135° 대조군이 정확히 0은 아니었다\n')
    w(f'- 축에 정렬된 박스에서는 두 대각선의 RBL이 같으므로 차이가 0이어야 한다. 그런데 블러 21 px 전체 객체에서 '
      f'{con("diag_control_45_minus_135", "all_gt", "none", 21)[0]} pp, MobileNet '
      f'{con("diag_control_45_minus_135", "all_gt", "v2_mobilenet", 21)[0]} pp로 CI가 0을 살짝 벗어났다. 장면 구조(기울어진 '
      '선의 방향 분포)나 복원 모델의 비대칭 같은, 형태와 무관한 방향 요인이 약 1 pp(CI 끝까지 보면 2 pp) 있을 수 있다는 뜻이다.\n'
      '- 형태와 무관한 방향 요인은 모든 형태 그룹의 ΔR에 똑같이 더해지므로 **상호작용 I(가로형 − 세로형)에서는 상쇄된다.** '
      '그러나 개별 그룹의 ΔR 부호는 이 크기의 요인에 흔들릴 수 있다. 예를 들어 블러 21 px 세로형(EV+V)의 ΔR '
      f'{con("dR_vertical_type", "all_gt", "none", 21)[0]} pp는 이 범위 안이라서, "세로형은 수평 블러에 더 약하다"를 '
      '단독으로 주장하지 않는다. 가로형의 ΔR(극가로형 '
      f'{gp("extreme_horizontal", "none")} pp)과 MobileNet 복원 뒤 전체 ΔR({gp("all", "v2_mobilenet", grouping="overall")} pp)은 '
      '이 범위보다 크다.\n')
    w('### 10-6. H2는 연속 AR로는 지지되지만 그룹 비교로는 판단 보류\n')
    w('- GLM의 v90 × log2AR 계수는 모든 길이·방법에서 음수였다(8-3절). 그러나 "극세로형 vs 세로형", "극가로형 vs 가로형" '
      '같은 인접 그룹 비교는 대부분 CI가 0을 포함했다. 격차가 AR을 따라 완만하게 변해서, 인접 그룹 차이를 구별하기에는 '
      '표본이 부족하다. "극단적일수록 커진다"는 경향은 있지만 그룹 단위로 확정할 수는 없다.\n')

    w('## 11. 주요 발견\n')
    w(f'1. **블러만 있을 때는 형태 × 방향 효과가 가설 방향으로 존재하지만 작다(수 pp).** 사전에 정한 주 검정 P1(I = '
      f'{N.get(M.PRIM, q(id="P1"), "estimate", "{:+.1f}", 100)} pp)과 P2(GLM 계수 '
      f'{N.get(M.PRIM, q(id="P2"), "estimate", "{:+.3f}", 1)}) 모두 Holm 보정 후에도 가설과 일치했다. 크기 층별, person 단독 '
      '분석에서도 방향이 같다. 다만 세로형 쪽 효과는 작고, 전체 평균 ΔR은 0에 가깝다.\n'
      '2. **DeblurGAN-v2는 recall을 크게 올리지만, 수직 블러를 수평 블러보다 덜 고쳐서 방향 격차를 새로 만든다.** 형태와 '
      '상관없이 90°에서 불리하고, 회전 진단에서 네트워크가 보는 방향을 바꾸면 격차의 부호가 뒤집힌다. H3은 MobileNet에서 '
      '반대, Inception에서 판단 보류. PSNR에서는 이 편향이 잘 보이지 않는다.\n'
      '3. **실패를 설명하는 것은 절대 블러 길이보다 "물체 크기 대비 블러 길이"다(H5 원문 지지). 하지만 방향 투영(RBL)은 도움이 '
      '되지 않았다(사전 주 검정 P4는 가설과 반대).** '
      '방향 정보의 추가 기여는 통계적으로는 있으나 매우 작다.\n'
      f'4. 같은 클래스 안의 형태 반전(H4)은 표본이 작아({fl_n[0]}~{fl_n[1]}쌍) 확정할 수 없었다. AI 편집 데이터 실험을 위한 준비만 해 두었다.\n')
    return S


def rest_results2(M, have_models, have_rot, ROT):
    """Sections 14 and 15."""
    N, g, q = M.N, M.g, M.q
    S = []
    w = S.append

    def gp(grp, m, grouping='ar_group'):
        return g(M.GAP, 'dR', '{:+.1f}', 100, population='all_gt', grouping=grouping, group=grp, method=m,
                 blur_length=L0)

    w('## 14. 발표에 활용할 핵심 결론\n')
    w('- **질문**: 같은 길이의 모션 블러라도 방향이 물체 모양과 맞느냐에 따라 탐지가 달라지는가? 디블러링은 그 차이를 줄이는가?\n'
      '- **방법**: COCO 1000장, 객체 7574개를 4방향 × 3길이로 흐리게 하고, 복원 없음/MobileNet/Inception → YOLO11n. 객체 하나하나를 '
      '추적하고, 이미지 단위 부트스트랩으로 95% CI를 계산(그림: Fig 3, 4, 5).\n'
      f'- **결론 1**: 블러만 있을 때 가로로 긴 물체는 수직 블러에 더 약하다(극가로형 ΔR {gp("extreme_horizontal", "none")} pp, '
      f'21 px). 세로로 긴 물체의 반대 효과는 작다({gp("extreme_vertical", "none")} pp). 효과는 있지만 크지 않다.\n'
      f'- **결론 2**: 디블러링 후에는 수직 블러가 훨씬 불리해진다(전체 ΔR: 블러 {gp("all", "none", "overall")} → MobileNet '
      f'{gp("all", "v2_mobilenet", "overall")} pp). 이미지를 돌려서 복원하면 부호가 뒤집힌다 → 복원 모델의 방향 편향.\n'
      '- **결론 3**: 실패를 예측하는 데 "크기 대비 블러 길이"가 절대 길이보다 훨씬 낫다. 하지만 블러 방향으로 투영한 길이(RBL)는 '
      '방향 효과를 과장한다(Fig 6).\n'
      '- **한계**: 박스 비율 ≠ 자세, 합성 선형 블러, 모델 하나씩, 클래스 내 형태 반전 표본 부족(→ AI 편집 데이터 준비).\n')
    w('## 15. 교수님이 질문할 만한 사항과 답변\n')
    qa = [
        ('박스 종횡비가 정말 물체의 방향을 나타내나요?',
         '아닙니다. 그래서 결론을 "박스 모양"에 대한 것으로만 말합니다. 가로형 사람 박스를 눈으로 보니 누운 사람보다 앉음, '
         '잘림, 가림이 많았습니다. 같은 물체의 자세만 바꾼 비교는 AI 편집 데이터로 하려고 후보·프롬프트·주석 도구·실행 '
         '스크립트를 준비했습니다.'),
        ('0°와 90°의 차이가 물체 모양 때문인지, 장면의 수평/수직 구조 때문인지 어떻게 구분하나요?',
         '같은 객체의 0° vs 90° 결과를 짝지어 비교해 객체·이미지 자체의 차이를 없앴고, 그 차이(ΔR)가 박스 모양에 따라 '
         '어떻게 바뀌는지(I, GLM 상호작용)를 봤습니다. 형태와 무관한 장면 요인은 모든 형태에 똑같이 작용하므로 I에서는 '
         '상쇄됩니다. 그 크기는 45° vs 135° 대조군으로 가늠했는데 약 1 pp라서, 그보다 작은 개별 그룹의 ΔR(예: 세로형)은 '
         '단독으로 해석하지 않았습니다. 다만 장면 구조가 형태와 얽혀 있을 가능성(예: 가로형 물체가 수평선이 많은 장면에 많음)은 '
         '이 설계로 완전히 배제하지 못합니다.'),
        ('극단적인 모양의 물체는 작은 물체가 많은데, 크기 효과가 섞인 것 아닌가요?',
         '맞습니다. 그래서 그룹 간 recall 수준이 아니라 같은 객체의 방향 차이를 주 지표로 썼고, 크기 층별로 나눈 분석과 '
         'log 면적·클래스를 넣은 GLM, 같은 클래스 안 면적 매칭을 추가했습니다. 그래도 가설 방향의 상호작용이 남았습니다.'),
        ('왜 PSNR을 맞추지 않았나요? 질문 1에서는 맞췄잖아요.',
         '이번 질문은 "같은 물리적 길이"에서 방향만 바꾸는 것이 핵심이라 길이를 고정했습니다. 대신 방향별 PSNR·SSIM을 '
         '측정해 보고했습니다. 실제로 21 px에서도 방향마다 PSNR이 다르고, MobileNet 복원 후 90°의 PSNR은 대각선과 거의 같은데 '
         'mAP는 훨씬 낮습니다(10-2절).'),
        ('DeblurGAN-v2가 왜 수직 블러를 못 고치나요?',
         '입력을 90° 돌려 복원하면 격차의 부호가 뒤집히고, 돌려서 복원한 90° 블러의 recall이 그대로 복원한 0° 블러와 거의 '
         '같습니다(차이의 CI가 0 포함). 그래서 주된 원인은 장면이 아니라 네트워크가 보는 블러 방향으로 봅니다. 학습 데이터의 흔들림이 '
         '수평 방향에 치우쳤을 가능성이 있지만, 학습 데이터를 분석하지 않았으므로 확인된 사실은 아닙니다.'),
        ('RBL이 좋다는 건 결국 크기 효과 아닌가요?',
         '상당 부분 그렇습니다. 그래서 사전에 주 검정(P4)으로 방향을 뺀 상대 길이 L/√(WH)와 비교하기로 정했고, 방향을 넣은 RBL이 '
         '오히려 나빴습니다(가설과 반대로 보고). 방향의 기여는 '
         '전체 모형의 방향 × AR 항으로 따로 봤고, 통계적으로는 있지만 아주 작습니다. RBL은 이 프로젝트에서 제안한 지표이고 '
         '표준 지표가 아닙니다.'),
        ('비교를 이렇게 많이 하면 우연히 유의한 것이 나오지 않나요?',
         '그래서 21 px 90° 결과를 보기 전에 주 검정 4개를 정해 두고 Holm 보정을 했습니다. 나머지 표의 판정은 탐색적 결과로 '
         '구분해 적었습니다. 회전 진단은 결과를 본 뒤 추가한 사후 분석이라고 명시했습니다.'),
        ('신뢰구간을 왜 이미지 단위로 부트스트랩했나요?',
         '같은 이미지의 객체들은 조명·흔들림·배경을 공유해서 독립이 아닙니다. 이미지를 통째로 다시 뽑아 객체와 모든 조건을 함께 '
         '가져가야 CI가 너무 좁아지지 않습니다. 같은 이미지의 0°·90° 결과가 함께 뽑히므로 쌍 비교도 유지됩니다.'),
        ('DeblurGAN을 train 모드로 돌린 것은 문제가 아닌가요?',
         '원본 저장소의 predict.py가 그렇게 돌립니다(이미지마다 BN 통계 사용). 가중치는 바뀌지 않고 기울기도 계산하지 않습니다. '
         'eval 모드를 50장으로 시험해 보니 복원 효과가 거의 사라져서, 질문 1·2와 같은 방식을 유지했습니다.'),
        ('AI가 쓴 코드는 어떻게 검증했나요?',
         '커널 단위 시험(합·중심·방향·길이·선 영상), 객체 매칭 합계와 공식 TP의 일치(36개 run), 정성 이미지의 재생성 PSNR 대조, '
         'AI 데이터 스크립트의 파이프라인 시험, 수정한 평가 코드로 질문 1 조건 일부를 다시 돌려 기존 결과와 완전히 같은지 확인, '
         '문서 수치의 자동 재계산을 했습니다(부록 B).'),
    ]
    for qq, aa in qa:
        w(f'**Q. {qq}**  \nA. {aa}\n')
    return S


def appendix(M):
    N, q, table, OUT = M.N, M.q, M.table, M.OUT
    S = []
    w = S.append
    w('## 부록 A. 실행 명령어와 소요 시간\n')
    w('```bash\n'
      '# STEP 1-2 (EDA, 커널 검증)\n'
      'python scripts/rq3_eda.py\npython scripts/rq3_kernels.py\n'
      '# STEP 3 smoke test (50장, 5개 설정, GPU 메모리 기록)\nbash experiments/rq3/smoke/run_smoke.sh\n'
      '# STEP 3 본 실험 (36 run, 이어서 실행 가능, 우선순위: 21px 0/90 -> 21px 45/135 -> 11/31px)\n'
      'python scripts/run_rq3.py\n'
      '# 사후 진단: 회전 복원\npython scripts/rq3_rot_diag.py\n'
      '# STEP 4-10 분석 전체 (단계별 시간은 experiments/rq3/analysis_times.csv)\nbash scripts/run_rq3_analysis.sh\n'
      '```\n')
    rl = os.path.join(OUT, 'predictions', 'logs', 'run_log.csv')
    if os.path.exists(rl):
        r = pd.read_csv(rl)
        rows = []
        for t in r.itertuples():
            rows.append([t.model_tag, N.get('predictions/logs/run_log.csv', q(model_tag=t.model_tag), 'n_conditions',
                                            '{:.0f}', 1), t.start, t.end,
                         N.get('predictions/logs/run_log.csv', q(model_tag=t.model_tag), 'wall_s', '{:.0f}', 1)])
        w('본 실험(세 프로세스 동시 실행, `predictions/logs/run_log.csv`; 각 run의 evaluate.py 명령 전체도 이 파일에 있다):\n')
        w(table(['방법', '조건 수', '시작', '끝', '걸린 시간 (s)'], rows) + '\n')
    sm = os.path.join(OUT, 'smoke', 'wall_seconds.txt')
    if os.path.exists(sm):
        w('smoke test(50장 × 2조건, 모델 로딩 포함 벽시계 시간 s): ' + ', '.join(
            f'{a} {N.getkv("smoke/wall_seconds.txt", a)}' for a in (l.split()[0] for l in open(sm) if l.strip()))
          + '. GPU 메모리 최대 약 1.6 GB.\n')
    at = os.path.join(OUT, 'analysis_times.csv')
    if os.path.exists(at):
        a = pd.read_csv(at)
        w('분석 단계 시간(s, `analysis_times.csv`; 이 문서를 만드는 단계까지): ' + ', '.join(
            f'`{os.path.basename(r.step)}` {N.get("analysis_times.csv", q(step=r.step), "seconds", "{:g}", 1)}'
            for r in a.itertuples()) + '\n')
    w('## 부록 B. AI가 작성한 코드의 검증 기록\n')
    w('이 실험의 코드는 AI(Claude)가 작성했고, 아래 검사로 확인했다. 검사 결과 파일은 모두 `experiments/rq3/` 안에 있다.\n')
    w(table(['무엇을', '어떻게', '결과 파일'], [
        ['블러 커널의 방향·길이·정규화', '합, 무게중심, 주축 각도, 2차 모멘트 길이, 델타 영상, 평행/수직 선 영상 시험 + 그림 육안 확인',
         '`kernels/kernel_check.csv`, `kernels/kernels.png`'],
        ['실험 파이프라인이 검증한 커널을 그대로 쓰는가', '`apply_condition` 결과 == 저장된 커널로 직접 계산한 결과, 반복 실행 동일',
         '`kernels/pipeline_check.txt`'],
        ['객체 단위 매칭이 공식 평가와 같은가', '36개 run 모두 탐지 객체 수 합 == results.csv TP == per_image TP 합, 선명 recall == 질문 1',
         '`object_level/consistency_check.csv`'],
        ['정성 이미지가 실험과 같은 이미지인가', '실험 코드로 다시 만든 이미지의 PSNR == 실험 기록(0.01 dB 이내)',
         '`examples/regeneration_check.csv`'],
        ['AI 데이터용 실행 스크립트', '편집 안 한 원본으로 돌려 본 실험과 객체 판정 비교', '`ai_images/pipeline_test/pipeline_check.json`'],
        ['기존 질문 1·2 경로가 바뀌지 않았는가', '수정한 evaluate.py로 질문 1 조건 일부를 다시 돌려 기존 이미지별 결과와 비교',
         '`regression_check.json`'],
        ['문서 숫자', '모든 수치의 출처를 기록하고 다시 계산해 대조, 출처 없는 소수 금지', '`RQ3_numbers.json`, `scripts/rq3_numcheck.py`'],
        ['BN 모드 선택', 'train vs eval 모드 50장 비교', '`smoke/results.csv`'],
        ['병렬 실행 중 results.csv 손상', '파일 잠금 + 임시 파일 교체, 끝난 뒤 36행 확인', '`predictions/results.csv`'],
    ]) + '\n')
    w('## 부록 C. 결과 파일\n')
    w('- `config.json`: 실험 설정 전체\n- `eda/`: 객체 표(`objects.csv`), 그룹·크기·클래스 표, Fig 1, 대표 이미지\n'
      '- `kernels/`: 커널, 검증 표, 그림\n- `smoke/`: smoke test 결과, GPU 메모리 로그\n'
      '- `predictions/`: `results.csv`(run별 공식 지표), `detections/*.json`(run별 전체 예측), `per_image/*.csv`, 로그\n'
      '- `object_level/object_level.csv`: 객체 × 조건 원자료(전이 Maintained/Recovered/Lost/Failed, RBL 포함), 일치 검사\n'
      '- `metrics/`: 조건 지표, 그룹 recall, 방향 격차, 격차 감소, 회복률, 전이 확률(모두 CI 포함)\n'
      '- `statistics/`: 주 검정, 대비, GLM, RBL 모형, 실패율 구간, 신뢰도, 클래스 내 형태 반전\n'
      '- `diagnostic_rot90/`: 회전 복원 진단\n- `figures/`: Fig 1~7, 보조 그림(PNG 200 dpi + SVG)\n'
      '- `examples/`: 정성 비교 이미지, 사례 규칙별 개수\n- `ai_image_candidates/`, `ai_images/`: AI 데이터 준비물(이미지 없음)\n')
    return S
