"""Write RESULTS.md for questions 1 and 2 (direction change, 2026-12-14). Every number is read from a file:

  experiments/eval/results.csv                    evaluation rows (scripts/evaluate.py)
  experiments/q1_data/summary_5level.csv          blur levels: kernel size, blurred-image PSNR
  experiments/q1_data/classic_params.json         Wiener / Richardson-Lucy parameters (tuned on the calib split)
  experiments/eval/summary_q12/scatter_corr.csv   correlations (scripts/summarize_q12.py)
  experiments/eval/summary_q12/observations.md    observed facts (scripts/write_observations_q12.py; inserted as is)

The previous version of this script (questions B/C, fine-tuning) is in git commit 60c9b52.
Usage: python scripts/make_results_md.py [--out RESULTS.md]
"""
import argparse
import csv
import json
import os

LEVELS = [28, 26, 24, 22, 20]
BLURS = [('linear', '선형'), ('traj', '궤적')]
EXTREME = {'traj_20db'}
Q1 = [('none', '복원 없음'), ('v2_mobilenet', 'v2-MobileNet'), ('v2_inception', 'v2-Inception'),
      ('wiener_known', 'Wiener (커널 앎)'), ('rl_known', 'RL (커널 앎)')]
Q2 = [('none', '처리 없음'), ('v2_mobilenet', 'v2-MobileNet'), ('median3_v2_mobilenet', 'median→v2-MobileNet'),
      ('v2_inception', 'v2-Inception'), ('median3_v2_inception', 'median→v2-Inception')]
NOISES = [('sp', 'salt & pepper', '밀도 {}%', [0, 1, 3, 5]), ('g', 'Gaussian', 'σ={}', [0, 5, 10, 15])]


def f(x, nd):
    return '' if x in (None, '') else f'{float(x):.{nd}f}'


def table(headers, body, left=1):
    out = ['| ' + ' | '.join(headers) + ' |',
           '|' + '|'.join('---' if i < left else '--:' for i in range(len(headers))) + '|']
    return '\n'.join(out + ['| ' + ' | '.join(r) + ' |' for r in body])


def cond_label(cond):
    blur, lvl = cond.split('_', 1)
    name = dict(BLURS)[blur] + ' ' + lvl.replace('db', 'dB')
    return name + (' **(극한)**' if cond in EXTREME else '')


def noise_cond(blur, kind, lvl):
    return f'{blur}_24db' if lvl == 0 else f'{blur}_24db+{kind}{lvl}'


class Res:
    def __init__(self, path):
        self.R = {(r['model_tag'], r['condition']): r for r in csv.DictReader(open(path))}

    def get(self, tag, cond, k):
        r = self.R.get((tag, cond))
        return float(r[k]) if r and r.get(k) not in (None, '') else None

    def has(self, tag, cond):
        return (tag, cond) in self.R

    def gap(self, tag, cond):
        m, n, s = self.get(tag, cond, 'map50_95'), self.get('none', cond, 'map50_95'), self.get('none', 'sharp',
                                                                                                   'map50_95')
        return None if tag == 'none' or None in (m, n, s) else (m - n) / (s - n)


def pivot(R, conds, methods, fn, nd, label_fn):
    present = [(t, lab) for t, lab in methods if any(R.has(t, c) for c in conds)]
    body = []
    for c in conds:
        row = [label_fn(c)]
        for t, _ in present:
            x = fn(t, c)
            row.append('' if x is None else (f'{100 * x:.1f}%' if nd == '%' else f'{x:.{nd}f}'))
        body.append(row)
    return [lab for _, lab in present], body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='experiments/eval/results.csv')
    ap.add_argument('--levels', default='experiments/q1_data/summary_5level.csv')
    ap.add_argument('--classic', default='experiments/q1_data/classic_params.json')
    ap.add_argument('--summary', default='experiments/eval/summary_q12')
    ap.add_argument('--out', default='RESULTS.md')
    a = ap.parse_args()
    R = Res(a.results)
    K = {r['condition']: r for r in csv.DictReader(open(a.levels))}
    cp = json.load(open(a.classic))
    q1c = [f'{b}_{t}db' for b, _ in BLURS for t in LEVELS]
    sharp = {k: R.get('none', 'sharp', k) for k in ('map50_95', 'map50', 'precision_c025', 'recall_c025')}

    md = ['# 결과 요약: 테스트 조건에 따른 YOLO 탐지 회복 (질문 1·2)', '',
          '이 문서의 표는 `scripts/make_results_md.py`가 아래 파일에서 숫자를 그대로 읽어 만든 것이다. '
          '"관찰한 사실" 절은 `scripts/write_observations_q12.py`가 같은 CSV에서 숫자를 계산해 만든다'
          '(어떤 비교를 적을지만 사람이 골랐다).', '',
          '- 평가 결과: `experiments/eval/results.csv` (행마다 `model_tag` × `condition`)',
          '- 블러 단계: `experiments/q1_data/summary_5level.csv`, 고전 복원 파라미터: '
          '`experiments/q1_data/classic_params.json`',
          '- 그래프와 표: `experiments/eval/summary_q12/`, 예시 그림: `experiments/eval/figures_q12/`', '',
          '## 0. 실험 조건', '',
          '- 평가 이미지: COCO val2017에서 시드를 고정해 고른 1000장(이전 단계와 같음). 탐지기: YOLO11n(COCO 사전학습), '
          'imgsz 640, conf 0.001, 이미지 한 장씩.',
          '- 모든 실험은 추론만 했다(학습 없음). DeblurGAN-v2는 공개 가중치(`fpn_mobilenet.h5`, `fpn_inception.h5`)를 '
          '원본 `predict.py`와 같은 방식으로 썼다.',
          '- 지표: PSNR·SSIM·LPIPS는 선명 원본 대비 이미지별 값의 평균. mAP는 pycocotools COCOeval. '
          'P/R은 IoU 0.5, score ≥ 0.25 기준.',
          '- **메운 비율** = (방법의 mAP50-95 − 같은 조건 복원 없음의 mAP50-95) / (선명 원본의 mAP50-95 − 같은 조건 '
          '복원 없음의 mAP50-95). 노이즈 조건에서 "복원 없음"은 블러+노이즈 이미지 그대로다.',
          f'- 선명 원본(복원 없음): mAP50-95 {f(sharp["map50_95"], 4)}, mAP50 {f(sharp["map50"], 4)}, '
          f'P {f(sharp["precision_c025"], 4)}, R {f(sharp["recall_c025"], 4)}.', '',
          '### 0-1. 블러 5단계 (질문 1)', '',
          '보정용 200장(평가 이미지와 겹치지 않음)에서 평균 PSNR이 목표값이 되도록 커널 크기를 정했다. '
          '아래 PSNR은 평가 1000장의 블러 이미지 평균이다. 커널 크기는 커널 값이 최댓값의 0.1% 이상인 영역의 가로·세로 중 '
          '큰 값(px)이다.', '']
    body = []
    for b, bn in BLURS:
        for t in LEVELS:
            c = f'{b}_{t}db'
            k = K[c]
            body.append([cond_label(c), k['param'], f(k['psnr_mean'], 3), f(k['kernel_extent_mean_px'], 2),
                         k['kernel_extent_max_px']])
    md += [table(['조건', '커널 파라미터', '블러 PSNR (dB)', '커널 크기 평균 (px)', '커널 크기 최대 (px)'], body), '',
           f'- **극한 조건:** 궤적 20dB는 {K["traj_20db"]["param"]}가 필요했고 커널 크기가 최대 '
           f'{K["traj_20db"]["kernel_extent_max_px"]}px이라, 표와 그래프에서 따로 표시했다'
           '(그래프에서는 속이 빈 표식과 회색 띠).', '',
           '### 0-2. 복원 방법', '',
           '- `none`: 복원 없음(블러 이미지를 그대로 탐지).',
           '- `v2_mobilenet`, `v2_inception`: DeblurGAN-v2 공개 가중치(블라인드: 커널을 모름).',
           f'- `wiener_known`: Wiener 필터, **실제 블러 커널을 안다고 가정**(nsr = {cp["wiener"]["nsr"]:g}).',
           f'- `rl_known`: Richardson-Lucy, **실제 블러 커널을 안다고 가정**({cp["rl"]["iters"]}회 반복).',
           '  - 두 고전 방법의 파라미터는 보정용 200장에서 10개 조건 평균 PSNR이 가장 높은 값 하나로 정했다.',
           '- DeblurGAN v1은 원저자의 가중치 링크가 모두 사라져서 넣지 않았다(CHANGES.md "DeblurGAN v1 시도").', '',
           '### 0-3. 노이즈 (질문 2)', '',
           f'- 블러는 24dB 단계(선형 {K["linear_24db"]["param"]}, 궤적 {K["traj_24db"]["param"]})로 고정하고, '
           '블러 다음에 노이즈를 더했다.',
           '- salt & pepper: 픽셀의 d%를 검정 또는 흰색으로 바꿈(반반). Gaussian: 픽셀·채널마다 σ·N(0,1)을 더하고 '
           '[0, 255]로 자름.',
           '- 처리 방법: 처리 없음 / v2 디블러링만 / 3×3 median 필터 후 v2 디블러링.', '']

    # ---------------------------------------------------------------- question 1
    md += ['## 1. 질문 1: 블러 강도·종류·디블러링 방법에 따른 탐지 회복', '',
           '그래프: `experiments/eval/summary_q12/q1_map.png`(mAP50-95), `q1_gap.png`(메운 비율).', '']
    for title, fn, nd in (('1-1. mAP50-95', lambda t, c: R.get(t, c, 'map50_95'), 4),
                          ('1-2. 메운 비율', R.gap, '%'),
                          ('1-3. mAP50', lambda t, c: R.get(t, c, 'map50'), 4),
                          ('1-4. PSNR (dB)', lambda t, c: R.get(t, c, 'psnr'), 2),
                          ('1-5. SSIM', lambda t, c: R.get(t, c, 'ssim'), 4),
                          ('1-6. LPIPS (낮을수록 원본에 가까움)', lambda t, c: R.get(t, c, 'lpips'), 4),
                          ('1-7. Precision (score ≥ 0.25)', lambda t, c: R.get(t, c, 'precision_c025'), 4),
                          ('1-8. Recall (score ≥ 0.25)', lambda t, c: R.get(t, c, 'recall_c025'), 4)):
        methods = [m for m in Q1 if not (nd == '%' and m[0] == 'none')]
        heads, body = pivot(R, q1c, methods, fn, nd, cond_label)
        if heads:
            md += [f'### {title}', '', table(['조건'] + heads, body), '']
    heads, body = [], []
    for c in q1c:
        for t, lab in Q1:
            if R.has(t, c):
                body.append([cond_label(c), lab] + [f(R.get(t, c, k), 4) for k in ('map_small', 'map_medium',
                                                                                   'map_large', 'ar100')])
    if body:
        md += ['### 1-9. 물체 크기별 mAP50-95와 AR100', '',
               table(['조건', '방법', 'mAP small', 'mAP medium', 'mAP large', 'AR100'], body, left=2), '']
    body = []
    for t, lab in Q1[1:]:
        rows = [(c, R.get(t, c, 'deblur_fwd_ms_mean'), R.get(t, c, 'deblur_e2e_ms_mean')) for c in q1c if R.has(t, c)]
        if rows:
            fw = [x[1] for x in rows if x[1] is not None]
            e2 = [x[2] for x in rows if x[2] is not None]
            body.append([lab, str(len(rows)), f'{min(fw):.2f} – {max(fw):.2f}', f'{min(e2):.2f} – {max(e2):.2f}'])
    if body:
        md += ['### 1-10. 처리 시간 (이미지 한 장, ms)', '',
               '조건별 평균값의 최소–최대. forward는 복원 계산만, e2e는 정규화·GPU 복사·후처리까지 포함(디스크 입출력 제외). '
               'RTX 4090. Wiener/RL은 커널을 만드는 시간을 포함하지 않는다(커널을 안다는 가정).', '',
               table(['방법', '조건 수', 'forward', 'e2e'], body), '']

    # ---------------------------------------------------------------- question 2
    # per blur type: the noise-free 24 dB row once, then salt & pepper levels, then Gaussian levels
    q2c = [(b, 'sp', 0) if i == 0 else x for b, _ in BLURS
           for i, x in enumerate([(b, 'sp', 0)] + [(b, k, l) for k, *_r, lvls in NOISES for l in lvls if l])]
    uniq = []
    if any(R.has(t, noise_cond(b, k, l)) for t, _ in Q2[1:] for b, k, l in q2c if l):
        md += ['## 2. 질문 2: 블러(24dB) + 노이즈에서 처리 방법에 따른 탐지 회복', '',
               '그래프: `experiments/eval/summary_q12/q2_map.png`. 노이즈 0은 질문 1의 24dB 조건과 같은 행이다.', '']
        lab = {(b, k, l): f'{dict(BLURS)[b]} 24dB + ' + ('노이즈 없음' if l == 0 else
                                                        f'{dict((n[0], n[1]) for n in NOISES)[k]} '
                                                        + dict((n[0], n[2]) for n in NOISES)[k].format(l))
               for b, k, l in q2c}
        uniq = [(noise_cond(b, k, l), lab[(b, k, l)]) for b, k, l in q2c]
        cl = dict(uniq)
        for title, fn, nd in (('2-1. mAP50-95', lambda t, c: R.get(t, c, 'map50_95'), 4),
                              ('2-2. 메운 비율', R.gap, '%'),
                              ('2-3. PSNR (dB)', lambda t, c: R.get(t, c, 'psnr'), 2),
                              ('2-4. LPIPS', lambda t, c: R.get(t, c, 'lpips'), 4),
                              ('2-5. Precision / Recall (score ≥ 0.25)', None, None)):
            if fn is None:
                present = [(t, l_) for t, l_ in Q2 if any(R.has(t, c) for c, _ in uniq)]
                body = [[l_] + [f'{f(R.get(t, c, "precision_c025"), 3)} / {f(R.get(t, c, "recall_c025"), 3)}'
                                if R.has(t, c) else '' for t, _ in present] for c, l_ in uniq]
                md += [f'### {title}', '', table(['조건'] + [l_ for _, l_ in present], body), '']
                continue
            methods = [m for m in Q2 if not (nd == '%' and m[0] == 'none')]
            heads, body = pivot(R, [c for c, _ in uniq], methods, fn, nd, lambda c: cl[c])
            md += [f'### {title}', '', table(['조건'] + heads, body), '']
        body = []
        conds = list(dict.fromkeys(c for c, _ in uniq))
        for t, lab_ in Q2[1:]:
            rows = [(R.get(t, c, 'deblur_fwd_ms_mean'), R.get(t, c, 'deblur_e2e_ms_mean')) for c in conds if R.has(t, c)]
            fw = [x[0] for x in rows if x[0] is not None]
            e2 = [x[1] for x in rows if x[1] is not None]
            if fw and e2:
                body.append([lab_, str(len(rows)), f'{min(fw):.2f} – {max(fw):.2f}', f'{min(e2):.2f} – {max(e2):.2f}'])
        if body:
            md += ['### 2-6. 처리 시간 (이미지 한 장, ms)', '',
                   '노이즈 없음 포함 질문 2 조건별 평균값의 최소–최대. median 필터 시간은 e2e에만 들어간다'
                   '(forward는 DeblurGAN-v2 계산만). 노이즈를 더하는 시간은 포함하지 않는다(입력 준비로 봄).', '',
                   table(['방법', '조건 수', 'forward', 'e2e'], body), '']

    # ---------------------------------------------------------------- correlation
    cp_path = os.path.join(a.summary, 'scatter_corr.csv')
    if os.path.exists(cp_path):
        C = list(csv.DictReader(open(cp_path)))
        md += ['## 3. 복원 지표와 탐지 성능의 일치 정도', '',
               '질문 1·2에서 평가한 모든 (방법, 조건) 행의 평균값으로 계산한 상관계수다(선명 원본 행 제외). '
               '그래프: `experiments/eval/summary_q12/scatter_restoration_vs_map.png`.', '',
               table(['복원 지표', '점 개수', 'Pearson r (vs mAP50-95)', 'Spearman ρ (vs mAP50-95)'],
                     [[r['metric'].upper(), r['n_points'], r['pearson_r'], r['spearman_rho']] for r in C]), '']
        body = []
        names = dict(Q1 + Q2)
        labels = {c: l_ for c, l_ in uniq}
        labels.update({c: cond_label(c) for c in q1c})  # question-1 rows keep their question-1 label
        # question 1 conditions: the four question-1 restoration methods; noise conditions: the four question-2 ones
        jobs = [(c, Q1) for c in q1c] + [(c, Q2) for c, _ in uniq if c not in q1c]
        for c, methods in jobs:
            cand = [(t, R.get(t, c, 'psnr'), R.get(t, c, 'map50_95')) for t, _ in methods if R.has(t, c)]
            cand = [x for x in cand if x[1] is not None and x[2] is not None and x[0] != 'none']
            if len(cand) >= 2:
                bp, bm = max(cand, key=lambda x: x[1]), max(cand, key=lambda x: x[2])
                body.append([labels[c], names[bp[0]], names[bm[0]], '같음' if bp[0] == bm[0] else '다름',
                             f'{bp[1]:.2f}', f'{bm[2]:.4f}'])
        if body:
            md += ['조건마다 처리 방법 중 PSNR이 가장 높은 방법과 mAP50-95가 가장 높은 방법(처리 없음 제외; 질문 1 조건은 '
                   '질문 1의 복원 방법 4개, 노이즈 조건은 질문 2의 처리 방법 4개 중에서):', '',
                   table(['조건', 'PSNR 최고 방법', 'mAP 최고 방법', '일치', '최고 PSNR (dB)', '최고 mAP50-95'], body,
                         left=4), '']

    md += ['## 4. 그림', '',
           '- `experiments/eval/summary_q12/q1_map.png`, `q1_gap.png`, `q2_map.png`, `scatter_restoration_vs_map.png`',
           '- `experiments/eval/figures_q12/success_failure/<조건>.png`: 고정 10장 중 성공·실패 사례'
           '(v2-MobileNet이 복원 없음보다 맞힌 물체 수(ΔTP)를 가장 많이 늘린 이미지 / 가장 적게 늘린 이미지), YOLO 상자 표시. '
           'ΔTP가 0보다 클 때만 "success", 0보다 작을 때만 "failure"로 표시하고, 0이면 "no TP gain / no TP loss"로 표시',
           '- `experiments/eval/figures_q12/scene_blur/<id>_<blur>.png`: 같은 장면의 블러 5단계 × 방법(가장 큰 물체 주변 crop)',
           '- `experiments/eval/figures_q12/scene_noise/<id>_<blur>.png`: 같은 장면의 노이즈 단계 × 처리 방법',
           '- 고정 10장: `experiments/q1_data/example_ids.json`', '']

    obs = os.path.join(a.summary, 'observations.md')
    md += ['## 5. 관찰한 사실', '', open(obs).read().strip() if os.path.exists(obs) else '(작성 전)', '']
    open(a.out, 'w').write('\n'.join(md))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
