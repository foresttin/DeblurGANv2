"""RQ3 STEP 5: metrics with image-clustered bootstrap CIs.

Input : experiments/rq3/object_level/object_level.csv, predictions/{results.csv, per_image/}, eval/results.csv
Output: experiments/rq3/metrics/
  condition_metrics.csv   per (method, condition): official COCO mAP (standard COCOeval, unchanged), P/R@0.25,
                          image mean PSNR/SSIM/LPIPS with 95% bootstrap CI
  group_recall.csv        recall per (population, grouping, group, method, length, angle), sharp rows included
  directional_gap.csv     dR = R_0 - R_90, G = |dR|, diagonal control dDiag = R_45 - R_135, with CIs
  gap_reduction.csv       G_blur - G_restored (with both absolute recalls) per restorer
  recovery_rate.csv       (R_restored - R_blur) / (R_sharp - R_blur), denominator flags
  transition_probs.csv    object-level P(Recovered | blur missed), P(Lost | blur detected), counts, n

Populations (never mixed):
  all_gt          every non-crowd GT (recall in the usual sense)
  sharp_detected  only GTs that YOLO detects on the sharp image (recall here = 'retention' under blur)

Bootstrap: images are resampled (multinomial weights over the 1000 images, B = 2000, seed 0); every object of a
resampled image comes along in every condition, so paired differences (same objects, same images) keep their
pairing. Ratio estimates = weighted sums / weighted counts. CI = 2.5 / 97.5 percentiles. Cells are not adjusted for
multiple comparisons; rq3_stats.py names the few primary tests.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import ANGLES, LENGTHS, OUT, PRED, cond_name  # noqa: E402

MET = os.path.join(OUT, 'metrics')
B = 2000
SEED = 0
TAGS = ['none', 'v2_mobilenet', 'v2_inception']
RESTORERS = ['v2_mobilenet', 'v2_inception']
LOG2AR_EDGES = [-np.inf, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, np.inf]


def log2ar_bin(v):
    labels = []
    for lo, hi in zip(LOG2AR_EDGES[:-1], LOG2AR_EDGES[1:]):
        labels.append(f'<= {hi:g}' if lo == -np.inf else (f'> {lo:g}' if hi == np.inf else f'({lo:g}, {hi:g}]'))
    return pd.cut(v, LOG2AR_EDGES, labels=labels, right=True).astype(str), labels


def bin_centre(label):
    edges = dict(zip(log2ar_bin(pd.Series([0.0]))[1], zip(LOG2AR_EDGES[:-1], LOG2AR_EDGES[1:])))
    lo, hi = edges[label]
    return lo + 0.25 if hi == np.inf else (hi - 0.25 if lo == -np.inf else (lo + hi) / 2)


def boot_weights(n_img, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=b).astype(np.float64)


def per_image(values, img_idx, n_img):
    """values: (n_obj, K) -> (n_img, K) sums."""
    out = np.zeros((n_img, values.shape[1]))
    np.add.at(out, img_idx, values)
    return out


def ratio(num, den, img_idx, n_img, W):
    """num, den: (n_obj, K) 0/1 arrays -> point (K,), reps (B, K), n_den (K,)."""
    sn, sd = per_image(num, img_idx, n_img), per_image(den, img_idx, n_img)
    with np.errstate(invalid='ignore', divide='ignore'):
        point = sn.sum(0) / sd.sum(0)
        reps = (W @ sn) / (W @ sd)
    return point, reps, den.sum(0)


def ci(reps):
    with np.errstate(invalid='ignore'):
        return np.nanpercentile(reps, 2.5, axis=0), np.nanpercentile(reps, 97.5, axis=0)


def p_two_sided(reps):
    """Bootstrap two-sided p for 'difference = 0': 2 x the share of replicates on the far side of 0, with the
    usual +1 correction, (k + 1) / (B + 1), so the smallest reportable p is about 2 / (B + 1) ~ 0.001."""
    r = reps[~np.isnan(reps)]
    if len(r) == 0:
        return np.nan
    k = min((r <= 0).sum(), (r >= 0).sum())
    return min(1.0, 2 * (k + 1) / (len(r) + 1))


def main():
    os.makedirs(MET, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT, 'object_level', 'object_level.csv'), low_memory=False)
    runs = [(t, cond_name(a, L), L, a) for L in LENGTHS for a in ANGLES for t in TAGS]
    have = set(zip(df.method, df.condition))
    runs = [r for r in runs if (r[0], r[1]) in have]
    run_ix = {(t, c): i for i, (t, c, _, _) in enumerate(runs)}

    obj = df.drop_duplicates('annotation_id').set_index('annotation_id').sort_index()
    det = df.pivot_table(index='annotation_id', columns=['method', 'condition'], values='detected').sort_index()
    D = np.stack([det[(t, c)].to_numpy() for t, c, _, _ in runs], axis=1)  # (n_obj, n_runs)
    S = obj.sharp_detected.to_numpy()[:, None].astype(float)
    imgs = np.sort(obj.image_id.unique())
    n_img = len(imgs)
    img_idx = np.searchsorted(imgs, obj.image_id.to_numpy())
    W = boot_weights(n_img)

    obj = obj.copy()
    obj['log2ar_bin'], bins = log2ar_bin(obj.log_aspect_ratio)
    groupings = {'overall': pd.Series('all', index=obj.index), 'ar_group': obj.aspect_ratio_group,
                 'size_group': obj.object_size_group,
                 'ar_group_x_size': obj.aspect_ratio_group + '|' + obj.object_size_group,
                 'log2ar_bin': obj.log2ar_bin, 'category': obj.category_name}
    cat_n = obj.category_name.value_counts()
    keep_cats = set(cat_n[cat_n >= 50].index)

    rec_rows, gap_rows, red_rows, rr_rows, tr_rows = [], [], [], [], []
    for pop in ['all_gt', 'sharp_detected']:
        pmask = np.ones(len(obj), bool) if pop == 'all_gt' else (obj.sharp_detected.to_numpy() == 1)
        for gname, gser in groupings.items():
            for gval in sorted(gser.unique()):
                if gname == 'category' and gval not in keep_cats:
                    continue
                m = pmask & (gser.to_numpy() == gval)
                if m.sum() == 0:
                    continue
                Dm, ix = D[m], img_idx[m]
                ones = np.ones_like(Dm)
                pt, reps, nden = ratio(Dm, ones, ix, n_img, W)
                spt, sreps, _ = ratio(S[m], np.ones((m.sum(), 1)), ix, n_img, W)
                n_im = len(np.unique(ix))
                base = dict(population=pop, grouping=gname, group=gval, n_objects=int(m.sum()), n_images=n_im)
                lo, hi = ci(sreps)
                rec_rows.append(dict(base, method='sharp', blur_length=0, blur_angle=np.nan, recall=spt[0],
                                     ci_lo=lo[0], ci_hi=hi[0]))
                lo, hi = ci(reps)
                for (t, c, L, a), i in zip(runs, range(len(runs))):
                    rec_rows.append(dict(base, method=t, blur_length=L, blur_angle=a, recall=pt[i],
                                         ci_lo=lo[i], ci_hi=hi[i]))
                # directional gap and diagonal control
                for t in TAGS:
                    for L in LENGTHS:
                        k = {a: run_ix.get((t, cond_name(a, L))) for a in ANGLES}
                        if k[0] is None or k[90] is None:
                            continue
                        d = reps[:, k[0]] - reps[:, k[90]]
                        dpt = pt[k[0]] - pt[k[90]]
                        dlo, dhi = ci(d)
                        glo, ghi = ci(np.abs(d))
                        row = dict(base, method=t, blur_length=L, sharp_recall=spt[0], R_0=pt[k[0]], R_90=pt[k[90]],
                                   dR=dpt, dR_ci_lo=dlo, dR_ci_hi=dhi, dR_p_boot=p_two_sided(d),
                                   G=abs(dpt), G_ci_lo=glo, G_ci_hi=ghi,
                                   n_only_0=int(((Dm[:, k[0]] == 1) & (Dm[:, k[90]] == 0)).sum()),
                                   n_only_90=int(((Dm[:, k[0]] == 0) & (Dm[:, k[90]] == 1)).sum()))
                        if k[45] is not None and k[135] is not None:
                            dd = reps[:, k[45]] - reps[:, k[135]]
                            a_, b_ = ci(dd)
                            row.update(R_45=pt[k[45]], R_135=pt[k[135]], dDiag=pt[k[45]] - pt[k[135]],
                                       dDiag_ci_lo=a_, dDiag_ci_hi=b_, dDiag_p_boot=p_two_sided(dd))
                        gap_rows.append(row)
                # gap reduction, recovery rate, transitions
                for t in RESTORERS:
                    for L in LENGTHS:
                        kb = {a: run_ix.get(('none', cond_name(a, L))) for a in ANGLES}
                        kr = {a: run_ix.get((t, cond_name(a, L))) for a in ANGLES}
                        if all(kb[a] is not None and kr[a] is not None for a in (0, 90)):
                            gb = reps[:, kb[0]] - reps[:, kb[90]]
                            gr = reps[:, kr[0]] - reps[:, kr[90]]
                            red = np.abs(gb) - np.abs(gr)
                            lo_, hi_ = ci(red)
                            Gb = abs(pt[kb[0]] - pt[kb[90]])
                            Gr = abs(pt[kr[0]] - pt[kr[90]])
                            red_rows.append(dict(base, restorer=t, blur_length=L, sharp_recall=spt[0],
                                                 R_blur_0=pt[kb[0]], R_blur_90=pt[kb[90]],
                                                 R_rest_0=pt[kr[0]], R_rest_90=pt[kr[90]],
                                                 dR_blur=pt[kb[0]] - pt[kb[90]], dR_rest=pt[kr[0]] - pt[kr[90]],
                                                 G_blur=Gb, G_rest=Gr, gap_reduction=Gb - Gr,
                                                 gap_reduction_ci_lo=lo_, gap_reduction_ci_hi=hi_,
                                                 gap_reduction_p_boot=p_two_sided(red)))
                        for a in ANGLES:
                            if kb[a] is None or kr[a] is None:
                                continue
                            den_pt = spt[0] - pt[kb[a]]
                            den_r = sreps[:, 0] - reps[:, kb[a]]
                            num_r = reps[:, kr[a]] - reps[:, kb[a]]
                            with np.errstate(invalid='ignore', divide='ignore'):
                                rr_r = np.where(den_r > 0, num_r / den_r, np.nan)
                                rr_pt = (pt[kr[a]] - pt[kb[a]]) / den_pt if den_pt != 0 else np.nan
                            lo_, hi_ = ci(rr_r)
                            dlo, dhi = ci(den_r)
                            flag = ('denominator<=0' if den_pt <= 0 else
                                    ('denominator_ci_includes_0' if dlo <= 0 else
                                     ('denominator<0.02' if den_pt < 0.02 else '')))
                            rr_rows.append(dict(base, restorer=t, blur_length=L, blur_angle=a, R_sharp=spt[0],
                                                R_blur=pt[kb[a]], R_rest=pt[kr[a]], denominator=den_pt,
                                                recovery_rate=rr_pt, rr_ci_lo=lo_, rr_ci_hi=hi_, flag=flag))
                            bd, rd = Dm[:, kb[a]], Dm[:, kr[a]]
                            cnt = dict(Maintained=int(((bd == 1) & (rd == 1)).sum()),
                                       Recovered=int(((bd == 0) & (rd == 1)).sum()),
                                       Lost=int(((bd == 1) & (rd == 0)).sum()),
                                       Failed=int(((bd == 0) & (rd == 0)).sum()))
                            prc, prr, nrc = ratio(((bd == 0) & (rd == 1))[:, None].astype(float),
                                                  (bd == 0)[:, None].astype(float), ix, n_img, W)
                            pls, plr, nls = ratio(((bd == 1) & (rd == 0))[:, None].astype(float),
                                                  (bd == 1)[:, None].astype(float), ix, n_img, W)
                            a1, b1 = ci(prr)
                            a2, b2 = ci(plr)
                            tr_rows.append(dict(base, restorer=t, blur_length=L, blur_angle=a, **cnt,
                                                P_recover=prc[0], P_recover_ci_lo=a1[0], P_recover_ci_hi=b1[0],
                                                P_recover_den=int(nrc[0]), P_loss=pls[0], P_loss_ci_lo=a2[0],
                                                P_loss_ci_hi=b2[0], P_loss_den=int(nls[0])))

    pd.DataFrame(rec_rows).to_csv(os.path.join(MET, 'group_recall.csv'), index=False, float_format='%.6g')
    pd.DataFrame(gap_rows).to_csv(os.path.join(MET, 'directional_gap.csv'), index=False, float_format='%.6g')
    pd.DataFrame(red_rows).to_csv(os.path.join(MET, 'gap_reduction.csv'), index=False, float_format='%.6g')
    pd.DataFrame(rr_rows).to_csv(os.path.join(MET, 'recovery_rate.csv'), index=False, float_format='%.6g')
    pd.DataFrame(tr_rows).to_csv(os.path.join(MET, 'transition_probs.csv'), index=False, float_format='%.6g')

    # image-level metrics per condition (official mAP from results.csv, image-mean PSNR/SSIM/LPIPS + CI)
    res = pd.read_csv(os.path.join(PRED, 'results.csv'))
    r1 = pd.read_csv(os.path.join(os.path.dirname(OUT), 'eval', 'results.csv'))
    sharp = r1[(r1.model_tag == 'none') & (r1.condition == 'sharp')]
    keep = ['model_tag', 'condition', 'n_images', 'psnr', 'ssim', 'lpips', 'map50_95', 'map50', 'map_small',
            'map_medium', 'map_large', 'ar100', 'precision_c025', 'recall_c025', 'tp', 'fp', 'n_gt',
            'deblur_e2e_ms_mean', 'yolo_ms_mean', 'g_mode']
    cm = pd.concat([sharp.reindex(columns=keep), res[res.n_images == 1000].reindex(columns=keep)], ignore_index=True)
    for col in ('psnr', 'ssim', 'lpips'):
        cm[f'{col}_ci_lo'], cm[f'{col}_ci_hi'] = np.nan, np.nan
    for i, r in cm.iterrows():
        if r.condition == 'sharp':
            continue
        pi = pd.read_csv(os.path.join(PRED, 'per_image', f'{r.model_tag}__{r.condition}.csv'))
        pi = pi.set_index('image_id').reindex(imgs)
        for col in ('psnr', 'ssim', 'lpips'):
            v = pi[col].to_numpy()
            reps = (W @ v) / n_img
            cm.loc[i, [f'{col}_ci_lo', f'{col}_ci_hi']] = np.percentile(reps, [2.5, 97.5])
    cm['blur_angle'] = cm.condition.str.extract(r'dir_a(\d+)_')[0].astype(float)
    cm['blur_length'] = cm.condition.str.extract(r'_l(\d+)$')[0].astype(float)
    cm.to_csv(os.path.join(MET, 'condition_metrics.csv'), index=False, float_format='%.6g')
    print(f'runs used: {len(runs)}; groups: {len(rec_rows)} recall cells; B = {B}')


if __name__ == '__main__':
    main()
