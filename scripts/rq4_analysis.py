"""RQ4 analysis: metrics with image-cluster bootstrap CIs, primary tests, hypothesis verdicts.
Rules: RQ4_EXPERIMENT_PLAN.md sections 5-6 (locked) + RQ4_RUN_NOTES.md section 5 (fixed before the results).

Input : experiments/rq4/object_level/{<ds>_matrix.npz, objects_<ds>.csv}, results via rq4_common.load_results
Output: experiments/rq4/metrics/*.csv, experiments/rq4/statistics/*.csv

Every quantity is carried as a vector q of length B + 1: q[0] = estimate on the full data, q[1:] = the B bootstrap
replicates (images resampled with multinomial weights, B = 2000, seed 0, ONE weight matrix per dataset shared by
every comparison). Absolute values, minima, SDs and differences are therefore recomputed in every replicate.
95% CI = 2.5 / 97.5 percentiles of q[1:]; p = two-sided bootstrap p, 2 (k + 1) / (B + 1) (rq3_metrics.p_two_sided).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_metrics import boot_weights, p_two_sided  # noqa: E402
from rq4_common import (ANGLES, BACKBONES, CMP_TYPES, DS, HOLDOUT_METHODS, LETTER_OF, METHODS, NAME, RESTORE, RQ4,  # noqa: E402
                        compound, dcond, dirs, load_results, tag)

OL = os.path.join(RQ4, 'object_level')
MET = os.path.join(RQ4, 'metrics')
ST = os.path.join(RQ4, 'statistics')
EQ = 0.01  # +-1 pp equivalence margin (plan section 6)
AR_GROUPS = ['extreme_vertical', 'vertical', 'square', 'horizontal', 'extreme_horizontal']
AR_SHORT = {'extreme_vertical': 'EV', 'vertical': 'V', 'square': 'S', 'horizontal': 'H', 'extreme_horizontal': 'EH'}
SIZE_GROUPS = ['small', 'medium', 'large']


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def summ(q):
    r = q[1:]
    with np.errstate(invalid='ignore'):
        lo, hi = np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)
    return dict(est=float(q[0]), lo=float(lo), hi=float(hi), p=float(p_two_sided(r)))


def parse_tag(t):
    if t == 'none':
        return '', '0'
    bb, p = t.split('_', 1)
    return bb, LETTER_OF[p]


def parse_cond(c):
    """-> family, angle, length, compound type"""
    if c == 'sharp':
        return 'sharp', None, None, ''
    if c.startswith('dir_'):
        return 'single', int(c[5:8]), int(c.split('_l')[1]), ''
    a1, a2 = c[6:].split('_l')[0].split('+')
    typ = f'{int(a1)}+{int(a2)}'
    return ('compound_same' if c.endswith('_l21+21') else 'compound_psnr'), None, None, typ


class Data:
    def __init__(self, ds):
        z = np.load(os.path.join(OL, f'{ds}_matrix.npz'))
        self.ds = ds
        self.D = z['detected'].astype(np.float64)
        self.runs = list(zip(z['run_tag'].tolist(), z['run_cond'].tolist()))
        self.col = {r: i for i, r in enumerate(self.runs)}
        self.img = z['image_id']
        self.n_img = len(self.img)
        self.img_idx = np.searchsorted(self.img, z['obj_image_id'])
        self.obj = pd.read_csv(os.path.join(OL, f'objects_{ds}.csv'))
        assert (self.obj.annotation_id.to_numpy() == z['annotation_id']).all()
        self.per = {k: z[f'img_{k}'] for k in ('psnr', 'ssim', 'lpips', 'tp', 'fp', 'n_gt')}
        self.W = boot_weights(self.n_img)
        self.res = load_results(ds)
        self._wt = {}
        sd = self.obj.sharp_detected.to_numpy()
        ar, sz = self.obj.aspect_ratio_group.to_numpy(), self.obj.object_size_group.to_numpy()
        self.masks = {'all': np.ones(len(self.obj), bool), 'sharp': sd == 1}
        for g in AR_GROUPS:
            self.masks[f'ar:{AR_SHORT[g]}'] = ar == g
        for g in SIZE_GROUPS:
            self.masks[f'size:{g}'] = sz == g
        self.masks['ar:H+EH'] = np.isin(ar, ['horizontal', 'extreme_horizontal'])
        self.masks['ar:EV+V'] = np.isin(ar, ['extreme_vertical', 'vertical'])

    def has(self, t, c):
        return (t, c) in self.col

    def _sums(self, mask):
        if mask not in self._wt:
            m = self.masks[mask].astype(np.float64)
            T = np.zeros((self.n_img, self.D.shape[1]))
            np.add.at(T, self.img_idx, self.D * m[:, None])
            N = np.zeros(self.n_img)
            np.add.at(N, self.img_idx, m)
            self._wt[mask] = (T.sum(0), N.sum(), self.W @ T, self.W @ N)
        return self._wt[mask]

    def rec(self, t, c, mask='all'):
        """recall of run (t, c) on the objects of `mask` -> q (B + 1,)"""
        Ts, Ns, WT, WN = self._sums(mask)
        j = self.col[(t, c)]
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.concatenate([[Ts[j] / Ns], WT[:, j] / WN])

    def n_obj(self, mask):
        return int(self.masks[mask].sum())

    def img_mean(self, key, t, c, minus=None):
        """image-mean of a per-image quality metric (minus another run's, paired) -> q, or None if not finite"""
        x = self.per[key][:, self.col[(t, c)]].astype(np.float64)
        if minus is not None:
            x = x - self.per[key][:, self.col[minus]]
        if not np.isfinite(x).all():
            return None
        return np.concatenate([[x.mean()], self.W @ x / self.n_img])

    def res_val(self, t, c, k):
        r = self.res.get((t, c))
        return float(r[k]) if r is not None and r.get(k, '') != '' else np.nan


def dir_quantities(d, bb, m, length, mask='all'):
    """None if any direction is missing."""
    t = tag(bb, m)
    cs = dirs(length)
    if not all(d.has(t, c) for c in cs):
        return None
    R = {a: d.rec(t, c, mask) for a, c in zip(ANGLES, cs)}
    S = np.stack([R[a] for a in ANGLES])
    q = {f'R{a}': R[a] for a in ANGLES}
    q.update(dR=R[0] - R[90], absdR=np.abs(R[0] - R[90]), diag=R[45] - R[135], absdiag=np.abs(R[45] - R[135]),
             sd=S.std(axis=0), range=S.max(0) - S.min(0), worst=S.min(0), macro=S.mean(0))
    return q


def map_stats(d, bb, m, length):
    t = tag(bb, m)
    out = {}
    for k in ('map50_95', 'map50'):
        v = [d.res_val(t, c, k) for c in dirs(length)]
        out[f'{k}_mean_per_angle'] = float(np.mean(v))
        out[f'{k}_worst'] = float(np.min(v))
        for a, x in zip(ANGLES, v):
            out[f'{k}_a{a}'] = x
    for k in ('psnr', 'ssim', 'lpips', 'precision_c025'):  # image-mean quality and precision, mean of 4 directions
        v = [d.res_val(t, c, k) for c in dirs(length)]
        out[f'{k}_mean4'] = float(np.mean(v))
    return out


def methods_for(ds):
    return METHODS if ds == 'eval' else HOLDOUT_METHODS


def bbs_for(m):
    return BACKBONES


def main():
    os.makedirs(MET, exist_ok=True)
    os.makedirs(ST, exist_ok=True)
    data = {ds: Data(ds) for ds in DS if os.path.exists(os.path.join(OL, f'{ds}_matrix.npz'))}
    cmp_ = compound()

    # ---------------- run_metrics.csv: one row per run ----------------
    rows = []
    for ds, d in data.items():
        for (t, c) in d.runs:
            bb, m = parse_tag(t)
            fam, ang, L, typ = parse_cond(c)
            r = d.res[(t, c)]
            qa, qs = summ(d.rec(t, c, 'all')), summ(d.rec(t, c, 'sharp'))
            tp, ngt, fp = int(r['tp']), int(r['n_gt']), int(r['fp'])
            rows.append(dict(dataset=ds, method=m, method_name=NAME[m], backbone=bb, model_tag=t, condition=c,
                             family=fam, angle=ang, length=L, compound_type=typ,
                             map50_95=float(r['map50_95']), map50=float(r['map50']),
                             precision=float(r['precision_c025']), recall=float(r['recall_c025']),
                             tp=tp, fp=fp, fn=ngt - tp, n_gt=ngt,
                             psnr=float(r['psnr']) if r['psnr'] not in ('', 'inf') else np.nan,
                             ssim=float(r['ssim']) if r['ssim'] else np.nan,
                             lpips=float(r['lpips']) if r['lpips'] else np.nan,
                             recall_all=qa['est'], recall_all_lo=qa['lo'], recall_all_hi=qa['hi'],
                             recall_sharpdet=qs['est'], recall_sharpdet_lo=qs['lo'], recall_sharpdet_hi=qs['hi'],
                             n_sharpdet=d.n_obj('sharp'), source=r['source']))
    rm = pd.DataFrame(rows)
    rm.to_csv(os.path.join(MET, 'run_metrics.csv'), index=False, float_format='%.6g')

    # ---------------- direction metrics and comparisons with Standard ----------------
    drows, vrows, five = [], [], []
    for ds, d in data.items():
        for bb in BACKBONES:
            for L in (11, 21, 31):
                for pop in ('all', 'sharp'):
                    qs = {m: dir_quantities(d, bb, m, L, pop) for m in methods_for(ds)}
                    for m, q in qs.items():
                        if q is None:
                            continue
                        for k, v in q.items():
                            drows.append(dict(dataset=ds, backbone=bb, method=m, length=L, population=pop, stat=k,
                                              **summ(v)))
                        if pop == 'all':
                            for k, v in map_stats(d, bb, m, L).items():
                                drows.append(dict(dataset=ds, backbone=bb, method=m, length=L, population='all',
                                                  stat=k, est=v, lo=np.nan, hi=np.nan, p=np.nan))
                    A = qs.get('A')
                    if A is None:
                        continue
                    for m, q in qs.items():
                        if q is None or m == 'A':
                            continue
                        comp = {f'dR{a}': q[f'R{a}'] - A[f'R{a}'] for a in ANGLES}
                        comp.update(dMacro=q['macro'] - A['macro'], gap_improvement=A['absdR'] - q['absdR'],
                                    dWorst=q['worst'] - A['worst'], diag_improvement=A['absdiag'] - q['absdiag'],
                                    dSD=q['sd'] - A['sd'], dRange=q['range'] - A['range'])
                        for k, v in comp.items():
                            vrows.append(dict(dataset=ds, backbone=bb, method=m, length=L, population=pop, stat=k,
                                              **summ(v)))
                        if pop == 'all':
                            ma, mm = map_stats(d, bb, 'A', L), map_stats(d, bb, m, L)
                            for k in ('map50_95_mean_per_angle', 'map50_95_worst', 'map50_mean_per_angle') + tuple(
                                    f'map50_95_a{a}' for a in ANGLES):
                                vrows.append(dict(dataset=ds, backbone=bb, method=m, length=L, population='all',
                                                  stat='d_' + k, est=mm[k] - ma[k], lo=np.nan, hi=np.nan, p=np.nan))
                        if L == 21 and pop == 'all' and m != '0':
                            sm, sg = summ(comp['dMacro']), summ(comp['gap_improvement'])
                            rc = ('개선' if sm['lo'] > 0 else '손실' if sm['hi'] < 0 else
                                  '유지' if (sm['lo'] >= -EQ and sm['hi'] <= EQ) else '판단 보류')
                            gc = '감소' if sg['lo'] > 0 else ('증가' if sg['hi'] < 0 else '불분명')
                            label = {('개선', '감소'): '전체 성능 개선 및 격차 감소',
                                     ('유지', '감소'): '전체 성능 유지 및 격차 감소',
                                     ('손실', '감소'): '성능 손실을 동반한 격차 감소',
                                     ('개선', '증가'): '전체 성능 개선 및 격차 증가',
                                     ('손실', '증가'): '전체 성능 및 방향 균형 모두 악화'}.get(
                                (rc, gc), f'해당 범주 없음(평균 recall {rc}, 격차 {gc})')
                            sw, s0 = summ(comp['dWorst']), summ(comp['dR0'])
                            five.append(dict(dataset=ds, backbone=bb, method=m, recall_class=rc, gap_class=gc,
                                             category=label, dMacro=sm['est'], dMacro_lo=sm['lo'], dMacro_hi=sm['hi'],
                                             gap_improvement=sg['est'], gi_lo=sg['lo'], gi_hi=sg['hi'],
                                             dWorst=sw['est'], dWorst_lo=sw['lo'], dWorst_hi=sw['hi'],
                                             dR0=s0['est'], dR0_lo=s0['lo'], dR0_hi=s0['hi']))
    pd.DataFrame(drows).to_csv(os.path.join(MET, 'direction_metrics.csv'), index=False, float_format='%.6g')
    pd.DataFrame(vrows).to_csv(os.path.join(MET, 'vs_standard.csv'), index=False, float_format='%.6g')
    pd.DataFrame(five).to_csv(os.path.join(ST, 'five_category.csv'), index=False, float_format='%.6g')

    # ---------------- primary tests (eval1000) and holdout replication ----------------
    def ptests(d, bbs, with_p5):
        out = []
        for bb in bbs:
            q = {m: dir_quantities(d, bb, m, 21) for m in ('A', 'C', 'D', 'E')}
            if any(v is None for v in q.values()):
                continue
            out.append(('P1', bb, '|ΔR_A| − |ΔR_C| (21 px)', '> 0', q['A']['absdR'] - q['C']['absdR']))
            out.append(('P2', bb, '4방향 평균 recall E − A', '> 0', q['E']['macro'] - q['A']['macro']))
            out.append(('P3', bb, '4방향 평균 recall E − D', '> 0', q['E']['macro'] - q['D']['macro']))
            out.append(('P4', bb, '최악 방향 recall E − C', '양측', q['E']['worst'] - q['C']['worst']))
            if with_p5:
                ok = all(d.has(tag(bb, m), cmp_[k]['psnr']) for k in CMP_TYPES for m in ('A', 'E'))
                if ok:
                    comp = np.mean([d.rec(tag(bb, 'E'), cmp_[k]['psnr']) - d.rec(tag(bb, 'A'), cmp_[k]['psnr'])
                                    for k in CMP_TYPES], axis=0)
                    single = np.mean([d.rec(tag(bb, 'E'), c) - d.rec(tag(bb, 'A'), c) for c in dirs(21)], axis=0)
                    out.append(('P5', bb, '(E − A) PSNR 맞춤 복합 4종 평균 − (E − A) 단일 21 px 4방향 평균', '> 0',
                                comp - single))
        return out

    def verdicts(tests, family):
        rows = []
        if not tests:
            return rows
        S = [summ(q) for *_, q in tests]
        ph = holm([s['p'] for s in S])
        for (pid, bb, stat, pred, q), s, h in zip(tests, S, ph):
            unc = s['lo'] > 0 or s['hi'] < 0
            if pid == 'P4':
                v = ('E 우위' if s['est'] > 0 else 'C 우위') if h < 0.05 else '차이 불분명'
            elif h < 0.05:
                v = '일치' if s['est'] > 0 else '반대'
            else:
                v = '판단 보류'
            rows.append(dict(family=family, test=pid, backbone=bb, statistic=stat, prediction=pred, **s, p_holm=h,
                             verdict=v, uncorrected_ci_excludes_0=unc,
                             note=('보정 전 CI는 0을 벗어났지만 Holm 보정 후 유의하지 않음' if unc and h >= 0.05 else '')))
        return rows

    prim = verdicts(ptests(data['eval'], BACKBONES, True), 'eval1000 주 검정 (Holm 10개)')
    hold = verdicts(ptests(data['holdout'], BACKBONES, False), 'holdout 반복 검정 (Holm 8개)') if 'holdout' in data else []
    pd.DataFrame(prim + hold).to_csv(os.path.join(ST, 'primary_tests.csv'), index=False, float_format='%.6g')

    # ---------------- compound blur ----------------
    d = data['eval']
    crow, svc = [], []
    for bb in BACKBONES:
        for setting in ('psnr', 'same'):
            for k in CMP_TYPES:
                c = cmp_[k][setting]
                for m in METHODS:
                    t = tag(bb, m)
                    if not d.has(t, c):
                        continue
                    q = d.rec(t, c)
                    row = dict(backbone=bb, setting=setting, compound_type=k, condition=c, method=m, stat='recall',
                               **summ(q))
                    crow.append(row)
                    for ref in ('A', 'D', '0'):
                        if m != ref and d.has(tag(bb, ref), c):
                            crow.append(dict(backbone=bb, setting=setting, compound_type=k, condition=c, method=m,
                                             stat=f'd_vs_{ref}', **summ(q - d.rec(tag(bb, ref), c))))
            for m, ref in (('E', 'A'), ('E', 'D'), ('C', 'A'), ('D', 'A'), ('F', 'A'), ('B', 'A'), ('E', 'C')):
                cs = [cmp_[k][setting] for k in CMP_TYPES]
                if not all(d.has(tag(bb, x), c) for x in (m, ref) for c in cs + dirs(21)):
                    continue
                comp = np.mean([d.rec(tag(bb, m), c) - d.rec(tag(bb, ref), c) for c in cs], axis=0)
                single = np.mean([d.rec(tag(bb, m), c) - d.rec(tag(bb, ref), c) for c in dirs(21)], axis=0)
                for what, q in (('compound_mean', comp), ('single21_mean', single), ('compound_minus_single', comp - single)):
                    svc.append(dict(backbone=bb, setting=setting, contrast=f'{m} − {ref}', what=what, **summ(q)))
    pd.DataFrame(crow).to_csv(os.path.join(MET, 'compound.csv'), index=False, float_format='%.6g')
    pd.DataFrame(svc).to_csv(os.path.join(MET, 'single_vs_compound.csv'), index=False, float_format='%.6g')

    # ---------------- shape / size groups (eval1000, 21 px) and interaction I ----------------
    grows, irows = [], []
    for bb in BACKBONES:
        qA = {g: dir_quantities(d, bb, 'A', 21, g) for g in d.masks if g.startswith(('ar:', 'size:'))}
        for m in METHODS:
            for g in d.masks:
                if not g.startswith(('ar:', 'size:')):
                    continue
                q = dir_quantities(d, bb, m, 21, g)
                if q is None:
                    continue
                for k in ('R0', 'R45', 'R90', 'R135', 'dR', 'absdR', 'macro', 'worst'):
                    grows.append(dict(backbone=bb, method=m, group=g, n_obj=d.n_obj(g), stat=k, **summ(q[k])))
                if m != 'A' and qA[g] is not None:
                    grows.append(dict(backbone=bb, method=m, group=g, n_obj=d.n_obj(g), stat='gap_improvement',
                                      **summ(qA[g]['absdR'] - q['absdR'])))
                    grows.append(dict(backbone=bb, method=m, group=g, n_obj=d.n_obj(g), stat='dMacro',
                                      **summ(q['macro'] - qA[g]['macro'])))
                # sharp original (Exp3) per group
                if m != '0' and d.has(tag(bb, m), 'sharp'):
                    rs = d.rec(tag(bb, m), 'sharp', g)
                    grows.append(dict(backbone=bb, method=m, group=g, n_obj=d.n_obj(g), stat='sharp_recall', **summ(rs)))
                    if m != 'A' and d.has(tag(bb, 'A'), 'sharp'):
                        grows.append(dict(backbone=bb, method=m, group=g, n_obj=d.n_obj(g), stat='sharp_d_vs_A',
                                          **summ(rs - d.rec(tag(bb, 'A'), 'sharp', g))))
            h, v = dir_quantities(d, bb, m, 21, 'ar:H+EH'), dir_quantities(d, bb, m, 21, 'ar:EV+V')
            if h is None:
                continue
            I = h['dR'] - v['dR']
            irows.append(dict(backbone=bb, method=m, stat='I', **summ(I)))
            irows.append(dict(backbone=bb, method=m, stat='dR_H+EH', **summ(h['dR'])))
            irows.append(dict(backbone=bb, method=m, stat='dR_EV+V', **summ(v['dR'])))
            if m != 'A':
                hA, vA = qA['ar:H+EH'], qA['ar:EV+V']
                if hA is not None:
                    irows.append(dict(backbone=bb, method=m, stat='I_minus_I_A', **summ(I - (hA['dR'] - vA['dR']))))
    pd.DataFrame(grows).to_csv(os.path.join(MET, 'group_direction.csv'), index=False, float_format='%.6g')
    pd.DataFrame(irows).to_csv(os.path.join(MET, 'interaction_I.csv'), index=False, float_format='%.6g')

    # ---------------- object transitions ----------------
    trows = []
    pairs = [('A', 'C'), ('A', 'D'), ('A', 'E'), ('D', 'E'), ('C', 'E')]
    for ds, dd in data.items():
        for bb in BACKBONES:
            for x, y in pairs:
                groups = [(c, c) for c in dirs(21)] + [('21px_pooled', None)]
                if ds == 'eval':
                    groups.append(('sharp', 'sharp'))
                for name, c in groups:
                    cs = dirs(21) if c is None else [c]
                    if not all(dd.has(tag(bb, mm), cc) for mm in (x, y) for cc in cs):
                        continue
                    for pop in ('all', 'sharp'):
                        mk = dd.masks[pop]
                        X = np.concatenate([dd.D[mk, dd.col[(tag(bb, x), cc)]] for cc in cs])
                        Y = np.concatenate([dd.D[mk, dd.col[(tag(bb, y), cc)]] for cc in cs])
                        n = len(X)
                        cnt = dict(kept=int(((X == 1) & (Y == 1)).sum()), gained=int(((X == 0) & (Y == 1)).sum()),
                                   lost=int(((X == 1) & (Y == 0)).sum()), failed=int(((X == 0) & (Y == 0)).sum()))
                        trows.append(dict(dataset=ds, backbone=bb, pair=f'{x}→{y}', condition=name, population=pop,
                                          n=n, **cnt, **{f'{k}_rate': v / n for k, v in cnt.items()},
                                          net=cnt['gained'] - cnt['lost'], net_rate=(cnt['gained'] - cnt['lost']) / n))
    pd.DataFrame(trows).to_csv(os.path.join(MET, 'transitions.csv'), index=False, float_format='%.6g')

    # ---------------- Exp3 sharp originals ----------------
    srows = []
    orig = ('none', 'sharp')
    for bb in BACKBONES:
        for m in RESTORE:
            t = tag(bb, m)
            if not d.has(t, 'sharp') or not d.has(*orig):
                continue
            q = d.rec(t, 'sharp')
            X, Y = d.D[:, d.col[orig]], d.D[:, d.col[(t, 'sharp')]]
            r = d.res[(t, 'sharp')]
            ro = d.res[orig]
            row = dict(backbone=bb, method=m, recall=summ(q)['est'],
                       recall_lo=summ(q)['lo'], recall_hi=summ(q)['hi'],
                       **{f'd_vs_original_{k}': v for k, v in summ(q - d.rec(*orig)).items()},
                       lost_vs_original=int(((X == 1) & (Y == 0)).sum()), gained_vs_original=int(((X == 0) & (Y == 1)).sum()),
                       n_sharp_detected=int(X.sum()), fp=int(r['fp']), fp_original=int(ro['fp']),
                       precision=float(r['precision_c025']), precision_original=float(ro['precision_c025']),
                       map50_95=float(r['map50_95']), map50_95_original=float(ro['map50_95']),
                       map50=float(r['map50']), map50_original=float(ro['map50']),
                       psnr=float(r['psnr']), ssim=float(r['ssim']), lpips=float(r['lpips']))
            if m != 'A' and d.has(tag(bb, 'A'), 'sharp'):
                row.update({f'd_vs_A_{k}': v for k, v in summ(q - d.rec(tag(bb, 'A'), 'sharp')).items()})
                for key in ('psnr', 'ssim', 'lpips'):
                    qq = d.img_mean(key, t, 'sharp', minus=(tag(bb, 'A'), 'sharp'))
                    if qq is not None:
                        row.update({f'd{key}_vs_A_{k}': v for k, v in summ(qq).items()})
            srows.append(row)
    pd.DataFrame(srows).to_csv(os.path.join(MET, 'sharp_original.csv'), index=False, float_format='%.6g')

    # ---------------- H4 / H6 / H7 ----------------
    h4 = []
    for bb in BACKBONES:
        qe, qf = dir_quantities(d, bb, 'E', 21), dir_quantities(d, bb, 'F', 21)
        if qe is None or qf is None:
            continue
        s = summ(qe['dR'] - qf['dR'])
        v = '일치' if (s['lo'] > 0 or s['hi'] < 0) else (
            '반대(순서 영향 없음, 동등성 범위 안)' if (s['lo'] >= -EQ and s['hi'] <= EQ) else '판단 보류')
        h4.append(dict(backbone=bb, statistic='ΔR(E) − ΔR(F), 21 px', **s, verdict=v))
        for k in ('macro', 'worst', 'absdR'):
            h4.append(dict(backbone=bb, statistic=f'{k}(E) − {k}(F), 21 px (참고)', **summ(qe[k] - qf[k]), verdict=''))
    pd.DataFrame(h4).to_csv(os.path.join(ST, 'h4_order.csv'), index=False, float_format='%.6g')

    h6 = []
    for bb in BACKBONES:
        for m in ('D', 'E', 'F'):
            if d.has(tag(bb, m), 'sharp') and d.has(tag(bb, 'A'), 'sharp'):
                h6.append(('sharp', bb, m, f'선명 원본 recall {m} − A', d.rec(tag(bb, m), 'sharp') - d.rec(tag(bb, 'A'), 'sharp')))
        for m in ('D', 'E', 'F'):
            qm, qa = dir_quantities(d, bb, m, 11), dir_quantities(d, bb, 'A', 11)
            if qm is not None and qa is not None:
                h6.append(('11px', bb, m, f'11 px 4방향 평균 recall {m} − A', qm['macro'] - qa['macro']))
    h6rows = []
    if h6:
        S = [summ(q) for *_, q in h6]
        ph = holm([s['p'] for s in S])
        for (cond, bb, m, stat, _), s, h in zip(h6, S, ph):
            v = ('일치' if s['est'] < 0 else '반대') if h < 0.05 else '판단 보류'
            h6rows.append(dict(condition=cond, backbone=bb, method=m, statistic=stat, prediction='< 0', **s, p_holm=h,
                               verdict=v, uncorrected_ci_excludes_0=bool(s['lo'] > 0 or s['hi'] < 0)))
    pd.DataFrame(h6rows).to_csv(os.path.join(ST, 'h6_cells.csv'), index=False, float_format='%.6g')

    h7 = []
    h7conds = dirs(21) + [cmp_[k]['psnr'] for k in CMP_TYPES] + ['sharp']
    for bb in BACKBONES:
        for c in h7conds:
            a = (tag(bb, 'A'), c)
            if not d.has(*a):
                continue
            for m in ('B', 'C', 'D', 'E', 'F'):
                t = tag(bb, m)
                if not d.has(t, c):
                    continue
                row = dict(backbone=bb, condition=c, family=parse_cond(c)[0], method=m)
                for key in ('psnr', 'ssim', 'lpips'):
                    qq = d.img_mean(key, t, c, minus=a)
                    s = summ(qq)
                    row.update({f'd{key}': s['est'], f'd{key}_lo': s['lo'], f'd{key}_hi': s['hi']})
                s = summ(d.rec(t, c) - d.rec(*a))
                row.update(drecall=s['est'], drecall_lo=s['lo'], drecall_hi=s['hi'])
                row['dmap50_95'] = d.res_val(t, c, 'map50_95') - d.res_val(*a, 'map50_95')
                row['dmap50'] = d.res_val(t, c, 'map50') - d.res_val(*a, 'map50')
                sp = np.sign(row['dpsnr']) if (row['dpsnr_lo'] > 0 or row['dpsnr_hi'] < 0) else 0
                sr = np.sign(row['drecall']) if (row['drecall_lo'] > 0 or row['drecall_hi'] < 0) else 0
                row.update(psnr_sig=int(sp), recall_sig=int(sr), opposite=bool(sp != 0 and sr != 0 and sp != sr),
                           psnr_sig_recall_same=bool(sp != 0 and sr == sp))
                h7.append(row)
    h7 = pd.DataFrame(h7)
    h7.to_csv(os.path.join(ST, 'h7_comparisons.csv'), index=False, float_format='%.6g')

    # ---------------- hypothesis verdicts ----------------
    def count_verdict(cells):
        n1 = sum(v == '일치' for v in cells)
        n2 = sum(v.startswith('반대') for v in cells)
        if cells and n1 == len(cells):
            return '지지'
        if n1 >= 1 and n2 == 0:
            return '부분 지지'
        if n1 >= 1 and n2 >= 1:
            return '부분 지지(엇갈림)'
        if n1 == 0 and n2 >= 1:
            return '가설과 반대'
        return '판단 보류'

    P = pd.DataFrame(prim + hold)
    hyp = []
    for h, pid in (('H1', 'P1'), ('H2', 'P2'), ('H3', 'P3'), ('H5', 'P5')):
        cells = P[P.test == pid] if len(P) else P
        vs = cells.verdict.tolist() if len(cells) else []
        exp_cells = 2 if h == 'H5' else 4
        hyp.append(dict(hypothesis=h, kind='주 가설', n_cells=len(vs), n_cells_planned=exp_cells,
                        n_match=sum(v == '일치' for v in vs), n_opposite=sum(v == '반대' for v in vs),
                        n_hold=sum(v == '판단 보류' for v in vs),
                        verdict=count_verdict(vs) if len(vs) == exp_cells else '미완료(칸 부족)'))
    for h, rows_, n_exp in (('H4', h4, 2), ('H6', h6rows, 12)):
        vs = [r['verdict'] for r in rows_ if r.get('verdict')]
        hyp.append(dict(hypothesis=h, kind='탐색적', n_cells=len(vs), n_cells_planned=n_exp,
                        n_match=sum(v == '일치' for v in vs), n_opposite=sum(v.startswith('반대') for v in vs),
                        n_hold=sum(v == '판단 보류' for v in vs),
                        verdict=count_verdict(vs) if len(vs) == n_exp else '미완료(칸 부족)'))
    if len(h7):
        n_opp = int(h7.opposite.sum())
        sig = h7[h7.psnr_sig != 0]
        all_same = bool(len(sig) > 0 and sig.psnr_sig_recall_same.all())
        v = '지지' if n_opp >= 1 else ('가설과 반대' if all_same else '판단 보류')
        hyp.append(dict(hypothesis='H7', kind='탐색적', n_cells=len(h7), n_cells_planned=90, n_match=n_opp,
                        n_opposite=int(sig.psnr_sig_recall_same.sum()), n_hold=int(len(h7) - n_opp),
                        verdict=v if len(h7) == 90 else '미완료(칸 부족)'))
    hyp = pd.DataFrame(hyp).sort_values('hypothesis')
    hyp.to_csv(os.path.join(ST, 'hypotheses.csv'), index=False)

    # spearman (descriptive) for H7
    if len(h7):
        from scipy.stats import spearmanr
        sp = []
        for name, sub in [('all', h7)] + [(bb, h7[h7.backbone == bb]) for bb in BACKBONES]:
            for x in ('dpsnr', 'dssim', 'dlpips'):
                for y in ('drecall', 'dmap50_95'):
                    rho, p = spearmanr(sub[x], sub[y])
                    sp.append(dict(subset=name, x=x, y=y, n=len(sub), spearman_rho=rho, p_asymptotic=p))
        pd.DataFrame(sp).to_csv(os.path.join(ST, 'h7_spearman.csv'), index=False, float_format='%.6g')

    # ---------------- cost vs benefit (needs latency/latency_summary.csv) ----------------
    lat_p = os.path.join(RQ4, 'latency', 'latency_summary.csv')
    if os.path.exists(lat_p):
        lat = pd.read_csv(lat_p)
        vs = pd.DataFrame(vrows)
        dmr = pd.DataFrame(drows)
        cb = []
        for bb in BACKBONES:
            la = lat[(lat.backbone == bb) & (lat.method == 'A')].iloc[0]
            for m in RESTORE:
                lm = lat[(lat.backbone == bb) & (lat.method == m)].iloc[0]
                row = dict(backbone=bb, method=m, n_forward=int(lm.n_forward), pipeline_ms=lm.pipeline_ms_mean,
                           extra_pipeline_ms_vs_A=lm.pipeline_ms_mean - la.pipeline_ms_mean,
                           e2e_ms=lm.e2e_ms_mean, extra_e2e_ms_vs_A=lm.e2e_ms_mean - la.e2e_ms_mean,
                           map50_95_mean_per_angle=float(dmr[(dmr.dataset == 'eval') & (dmr.backbone == bb) &
                                                             (dmr.method == m) & (dmr.length == 21) &
                                                             (dmr.stat == 'map50_95_mean_per_angle')].est.iloc[0]))
                if m != 'A':
                    sel = (vs.dataset == 'eval') & (vs.backbone == bb) & (vs.method == m) & (vs.length == 21) & \
                          (vs.population == 'all')
                    row['dmap50_95_vs_A'] = float(vs[sel & (vs.stat == 'd_map50_95_mean_per_angle')].est.iloc[0])
                    row['dmacro_recall_vs_A'] = float(vs[sel & (vs.stat == 'dMacro')].est.iloc[0])
                    extra = row['extra_pipeline_ms_vs_A']
                    row['dmap_pp_per_10ms'] = 100 * row['dmap50_95_vs_A'] / extra * 10 if extra > 0 else np.nan
                    row['dmacro_pp_per_10ms'] = 100 * row['dmacro_recall_vs_A'] / extra * 10 if extra > 0 else np.nan
                cb.append(row)
        pd.DataFrame(cb).to_csv(os.path.join(MET, 'cost_benefit.csv'), index=False, float_format='%.6g')

    # ---------------- run times (appendix) ----------------
    logs = []
    for ds in DS:
        p = os.path.join(DS[ds]['pred'], 'logs', 'run_log.csv')
        if os.path.exists(p):
            x = pd.read_csv(p)
            x['dataset'] = ds
            logs.append(x)
    if logs:
        lg = pd.concat(logs, ignore_index=True)
        lg = lg[lg.exit_code == 0]
        rows = []
        for tier, sub in [(t, lg[lg.tier == t]) for t in sorted(lg.tier.unique())] + [('ALL', lg)]:
            st, en = pd.to_datetime(sub.start), pd.to_datetime(sub.end)
            rows.append(dict(tier=tier, n_jobs=len(sub), n_runs=int(sub.n_conditions.sum()),
                             sum_process_wall_s=float(sub.wall_s.sum()), first_start=st.min().isoformat(),
                             last_end=en.max().isoformat(), wall_clock_s=float((en.max() - st.min()).total_seconds()),
                             wall_clock_min=float((en.max() - st.min()).total_seconds() / 60)))
        pd.DataFrame(rows).to_csv(os.path.join(MET, 'run_times.csv'), index=False, float_format='%.6g')

    print(hyp.to_string(index=False))
    if prim + hold:
        print(pd.DataFrame(prim + hold)[['family', 'test', 'backbone', 'est', 'lo', 'hi', 'p_holm', 'verdict']]
              .to_string(index=False))


if __name__ == '__main__':
    main()
