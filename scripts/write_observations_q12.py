"""Write experiments/eval/summary_q12/observations.md: observed facts for questions 1 and 2, no interpretation.

Every number in the text is computed here from experiments/eval/results.csv (and scatter_corr.csv); nothing is
typed by hand, so re-running after a re-evaluation keeps the text and the tables in step. Statements are chosen
by hand (which comparisons to state), but each one is phrased as a count or a range over the conditions, so it
stays true for whatever the CSV holds. The file is inserted as is into RESULTS.md section 5 by make_results_md.py.
Usage: python scripts/write_observations_q12.py
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_results_md import BLURS, EXTREME, LEVELS, Q1, Q2, Res  # noqa: E402

RES = 'experiments/eval/results.csv'
SUMMARY = 'experiments/eval/summary_q12'
LBL = dict(Q1 + Q2)
RESTORE_Q1 = ['v2_mobilenet', 'v2_inception', 'wiener_known', 'rl_known']
SP, G = [1, 3, 5], [5, 10, 15]


def m4(x):
    return f'{x:.4f}'


def pct(x):
    return f'{100 * x:.1f}%'


def cl(c):
    blur, rest = c.split('_', 1)
    s = dict(BLURS)[blur] + ' ' + rest.replace('db', 'dB').replace('+sp', ' + S&P ').replace('+g', ' + Gaussian σ=')
    if '+ S&P' in s:
        s += '%'
    return s + (' (극한)' if c in EXTREME else '')


def rng(vals, fmt):
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f'{fmt(lo)}~{fmt(hi)}'


def main():
    R = Res(RES)
    M = lambda t, c: R.get(t, c, 'map50_95')  # noqa: E731
    P = lambda t, c: R.get(t, c, 'psnr')  # noqa: E731
    sharp = M('none', 'sharp')
    q1c = [f'{b}_{t}db' for b, _ in BLURS for t in LEVELS]
    out = ['아래 숫자는 모두 `scripts/write_observations_q12.py`가 `experiments/eval/results.csv`에서 계산해 넣은 값이다. '
           '해석 없이 표에서 읽히는 사실만 적었다. "메운 비율" = (방법 mAP − 복원 없음 mAP) / (선명 원본 mAP − 복원 없음 mAP).', '',
           '### 질문 1', '']

    # 1. no restoration
    for b, name in BLURS:
        seq = ' → '.join(m4(M('none', f'{b}_{t}db')) for t in LEVELS)
        out.append(f'- 복원 없음 mAP50-95 ({name}, 28→20 dB): {seq}. 선명 원본은 {m4(sharp)}.')

    # 2. best method per condition
    for b, name in BLURS:
        parts = []
        for t in LEVELS:
            c = f'{b}_{t}db'
            best = max(RESTORE_Q1, key=lambda x: M(x, c))
            parts.append(f'{t} dB {LBL[best]} ({m4(M(best, c))})')
        out.append(f'- mAP50-95가 가장 높은 복원 방법 ({name}): ' + ', '.join(parts) + '.')

    # 3. Inception vs MobileNet
    win = [c for c in q1c if M('v2_inception', c) > M('v2_mobilenet', c)]
    lose = [c for c in q1c if c not in win]
    lose_txt = ', '.join(f'{cl(c)} ({m4(M("v2_inception", c))} vs {m4(M("v2_mobilenet", c))})' for c in lose)
    out.append(f'- v2-Inception의 mAP50-95가 v2-MobileNet보다 높은 조건: {len(win)}/{len(q1c)}개. '
               f'낮거나 같은 조건: {lose_txt or "없음"}.')

    # 4. known kernel vs best DeblurGAN-v2
    for b, name in BLURS:
        cs = [f'{b}_{t}db' for t in LEVELS]
        k_ge = [c for c in cs if max(M('wiener_known', c), M('rl_known', c)) >= max(M('v2_mobilenet', c),
                                                                                  M('v2_inception', c))]
        out.append(f'- {name}: 커널을 아는 방법(Wiener 또는 RL 중 높은 쪽)의 mAP50-95가 DeblurGAN-v2 두 모델 중 높은 쪽 '
                   f'이상인 조건 {len(k_ge)}/{len(cs)}개 '
                   f'({", ".join(f"{t} dB" for t in LEVELS if f"{b}_{t}db" in k_ge) or "없음"}).')

    # 5. gap closed ranges by method at 20 dB and over 28-22 dB
    for b, name in BLURS:
        c20 = f'{b}_20db'
        parts = [f'{LBL[t]} {pct(R.gap(t, c20))}' for t in RESTORE_Q1]
        out.append(f'- {cl(c20)} 메운 비율: ' + ', '.join(parts) + '.')

    # 6. PSNR vs mAP leader
    agree, dis = 0, []
    for c in q1c:
        bp = max(RESTORE_Q1, key=lambda x: P(x, c))
        bm = max(RESTORE_Q1, key=lambda x: M(x, c))
        if bp == bm:
            agree += 1
        else:
            dis.append(f'{cl(c)} (PSNR 최고 {LBL[bp]} {P(bp, c):.2f} dB, mAP 최고 {LBL[bm]} {m4(M(bm, c))})')
    out.append(f'- 복원 방법 4개 중 PSNR 최고 방법과 mAP50-95 최고 방법이 같은 조건: {agree}/{len(q1c)}개. '
               f'다른 조건: {"; ".join(dis) or "없음"}.')

    # 7. PSNR range of v2 vs known kernel on trajectory
    cs = [f'traj_{t}db' for t in LEVELS]
    gap_db = [min(P('wiener_known', c), P('rl_known', c)) - max(P('v2_mobilenet', c), P('v2_inception', c)) for c in cs]
    out.append(f'- 궤적 블러 5단계에서 커널을 아는 두 방법 중 낮은 쪽 PSNR과 DeblurGAN-v2 두 모델 중 높은 쪽 PSNR의 차이: '
               f'{rng(gap_db, lambda x: f"{x:+.2f}")} dB.')

    # ------------------------------------------------------------------ Q2
    out += ['', '### 질문 2 (블러 24 dB + 노이즈)', '']
    for b, name in BLURS:
        base = f'{b}_24db'
        out.append(f'- {name} 24 dB, 노이즈 없음 mAP50-95: 처리 없음 {m4(M("none", base))}, '
                   + ', '.join(f'{LBL[t]} {m4(M(t, base))}' for t in Q2_TAGS[1:]) + '.')

    def g_range(tags, levels, kind):
        return [R.gap(t, f'{b}_24db+{kind}{lv}') for b, _ in BLURS for t in tags for lv in levels]

    out.append(f'- salt & pepper 1/3/5%, 블러 2종(6개 조건) 메운 비율: v2-MobileNet 단독 '
               f'{rng(g_range(["v2_mobilenet"], SP, "sp"), pct)}, v2-Inception 단독 '
               f'{rng(g_range(["v2_inception"], SP, "sp"), pct)}, median→v2-MobileNet '
               f'{rng(g_range(["median3_v2_mobilenet"], SP, "sp"), pct)}, median→v2-Inception '
               f'{rng(g_range(["median3_v2_inception"], SP, "sp"), pct)}.')
    for b, name in BLURS:
        for t in ('median3_v2_mobilenet', 'median3_v2_inception'):
            seq = ' → '.join(m4(M(t, f'{b}_24db' if lv == 0 else f'{b}_24db+sp{lv}')) for lv in [0] + SP)
            out.append(f'- {LBL[t]} mAP50-95 ({name}, S&P 0→1→3→5%): {seq}.')
    sp_psnr_v2 = [P(t, f'{b}_24db+sp{lv}') - P('none', f'{b}_24db+sp{lv}')
                  for b, _ in BLURS for lv in SP for t in ('v2_mobilenet', 'v2_inception')]
    sp_psnr_med = [P(t, f'{b}_24db+sp{lv}') for b, _ in BLURS for lv in SP
                   for t in ('median3_v2_mobilenet', 'median3_v2_inception')]
    sp_lp = [R.get(t, f'{b}_24db+sp{lv}', 'lpips') for b, _ in BLURS for lv in SP for t in ('v2_mobilenet', 'v2_inception')]
    out.append(f'- S&P 6개 조건에서 v2 단독(두 모델)의 PSNR − 입력 PSNR: {rng(sp_psnr_v2, lambda x: f"{x:+.2f}")} dB, '
               f'LPIPS {rng(sp_lp, lambda x: f"{x:.4f}")}. median 적용 후 v2(두 모델)의 PSNR: '
               f'{rng(sp_psnr_med, lambda x: f"{x:.2f}")} dB.')
    no_noise = [(t, M(t, f'{b}_24db') - M(t.replace('median3_', ''), f'{b}_24db'))
                for b, _ in BLURS for t in ('median3_v2_mobilenet', 'median3_v2_inception')]
    out.append(f'- 노이즈 없음(블러 2종)에서 median 적용 − 미적용 mAP50-95 차이: '
               f'{rng([d for _, d in no_noise], lambda x: f"{x:+.4f}")}.')

    for b, name in BLURS:
        parts = []
        for lv in G:
            c = f'{b}_24db+g{lv}'
            best = max(Q2_TAGS, key=lambda x: M(x, c))
            parts.append(f'σ={lv} {LBL[best]} ({m4(M(best, c))})')
        out.append(f'- Gaussian 노이즈에서 mAP50-95가 가장 높은 방법 ({name}): ' + ', '.join(parts) + '.')
    for b, name in BLURS:
        seq = '; '.join(f'{LBL[t]} ' + ' → '.join(m4(M(t, f'{b}_24db' if lv == 0 else f'{b}_24db+g{lv}'))
                                                    for lv in [0] + G) for t in Q2_TAGS)
        out.append(f'- Gaussian σ 0→5→10→15 mAP50-95 ({name}): {seq}.')
    neg = [(t, c) for b, _ in BLURS for lv in SP for t in Q2_TAGS[1:] for c in [f'{b}_24db+sp{lv}']
           if M(t, c) < M('none', c)] + \
          [(t, c) for b, _ in BLURS for lv in G for t in Q2_TAGS[1:] for c in [f'{b}_24db+g{lv}']
           if M(t, c) < M('none', c)]
    out.append(f'- 노이즈 12개 조건 × 처리 4개 중 mAP50-95가 처리 없음보다 낮은 경우: {len(neg)}개'
               + (' (' + '; '.join(f'{cl(c)} {LBL[t]} {m4(M(t, c))} vs 처리 없음 {m4(M("none", c))}'
                                   for t, c in neg) + ')' if neg else '') + '.')
    nz = [f'{b}_24db+sp{lv}' for b, _ in BLURS for lv in SP] + [f'{b}_24db+g{lv}' for b, _ in BLURS for lv in G]
    dis2 = []
    for c in nz:
        bp = max(Q2_TAGS[1:], key=lambda x: P(x, c))
        bm = max(Q2_TAGS[1:], key=lambda x: M(x, c))
        if bp != bm:
            dis2.append(f'{cl(c)} (PSNR 최고 {LBL[bp]} {P(bp, c):.2f} dB, mAP 최고 {LBL[bm]} {m4(M(bm, c))})')
    out.append(f'- 노이즈 {len(nz)}개 조건에서 처리 방법 4개 중 PSNR 최고 방법과 mAP50-95 최고 방법이 같은 조건: '
               f'{len(nz) - len(dis2)}/{len(nz)}개. 다른 조건: {"; ".join(dis2) or "없음"}.')
    e2e = {t: [R.get(t, c, 'deblur_e2e_ms_mean') for b, _ in BLURS
               for c in [f'{b}_24db'] + [f'{b}_24db+sp{lv}' for lv in SP] + [f'{b}_24db+g{lv}' for lv in G]
               if R.has(t, c)] for t in Q2_TAGS[1:]}
    out.append('- 이미지 한 장 처리 시간(end-to-end 평균, ms, 질문 2 조건 범위): '
               + ', '.join(f'{LBL[t]} {rng(v, lambda x: f"{x:.2f}")}' for t, v in e2e.items()) + '.')

    # ------------------------------------------------------------------ correlation
    cp = os.path.join(SUMMARY, 'scatter_corr.csv')
    if os.path.exists(cp):
        C = {r['metric']: r for r in csv.DictReader(open(cp))}
        out += ['', '### 복원 지표와 mAP50-95', '',
                f'- 질문 1·2의 (방법, 조건) {C["psnr"]["n_points"]}개 점에서 mAP50-95와의 Spearman ρ: '
                + ', '.join(f'{k.upper()} {C[k]["spearman_rho"]}' for k in ('psnr', 'ssim', 'lpips'))
                + '; Pearson r: ' + ', '.join(f'{k.upper()} {C[k]["pearson_r"]}' for k in ('psnr', 'ssim', 'lpips'))
                + '.']
    out += ['', '- mAP50-95 차이의 통계적 불확실성(부트스트랩 신뢰구간 등)은 계산하지 않았다.']
    os.makedirs(SUMMARY, exist_ok=True)
    path = os.path.join(SUMMARY, 'observations.md')
    open(path, 'w').write('\n'.join(out) + '\n')
    print('wrote', path)


Q2_TAGS = [t for t, _ in Q2]

if __name__ == '__main__':
    main()
