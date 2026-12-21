"""RQ3 STEP 7 (COCO part): within-class shape flip, size-matched (H4).

Within one class, objects whose GT box is vertical-type (AR < 0.8) are compared with horizontal-type ones
(AR > 1.25); square-like boxes are left out. The box shape is only a proxy for the object's pose / viewpoint
(a 'horizontal person' box is often a crouching, cut-off or occluded person, see eda/representative/person.png).

Size matching: 1:1 nearest-neighbour on log2 annotation area, without replacement, caliper 0.5 (a factor of
~1.41 in area), the smaller orientation group is matched into the larger one, objects visited in a random
order (seed 0). Balance (standardised mean difference of log2 area) is written before and after matching.
H4 predicts dR_V = R_0 - R_90 < 0 for vertical-type and dR_H > 0 for horizontal-type boxes, i.e. flip = dR_H - dR_V > 0.
Bootstrap: image-clustered over the matched objects (B = 2000, seed 4).
Output: experiments/rq3/statistics/flip_class_counts.csv, flip_matching_balance.csv, flip_within_class.csv
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import LENGTHS, OUT, cond_name  # noqa: E402
from rq3_metrics import boot_weights, ci, p_two_sided  # noqa: E402
from rq3_stats import verdict  # noqa: E402

ST = os.path.join(OUT, 'statistics')
TAGS = ['none', 'v2_mobilenet', 'v2_inception']
CALIPER = 0.5
MIN_PAIRS = 10  # below this the class is listed but not analysed


def smd(a, b):
    s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2) if len(a) > 1 and len(b) > 1 else np.nan
    return (np.mean(a) - np.mean(b)) / s if s and s > 0 else np.nan


def match(v, h, rng):
    """v, h: DataFrames (annotation_id, log2_area). Returns list of (v_id, h_id)."""
    small, large, flip = (v, h, False) if len(v) <= len(h) else (h, v, True)
    pool = large[['annotation_id', 'log2_area']].to_numpy()
    used = np.zeros(len(pool), bool)
    pairs = []
    for i in rng.permutation(len(small)):
        aid, la = small.iloc[i][['annotation_id', 'log2_area']]
        dist = np.abs(pool[:, 1] - la)
        dist[used] = np.inf
        j = int(np.argmin(dist))
        if dist[j] <= CALIPER:
            used[j] = True
            pairs.append((int(pool[j, 0]), int(aid)) if flip else (int(aid), int(pool[j, 0])))
    return pairs


def main():
    os.makedirs(ST, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT, 'object_level', 'object_level.csv'), low_memory=False)
    obj = df.drop_duplicates('annotation_id').set_index('annotation_id')
    obj = obj.assign(shape=np.where(obj.aspect_ratio < 0.8, 'V', np.where(obj.aspect_ratio > 1.25, 'H', 'S')))
    det = df.pivot_table(index='annotation_id', columns=['method', 'condition'], values='detected')
    imgs = np.sort(obj.image_id.unique())
    W = boot_weights(len(imgs), seed=4)

    ns = obj[obj['shape'] != 'S']
    counts = ns.groupby(['category_name', 'shape']).size().unstack(fill_value=0).reindex(columns=['V', 'H'],
                                                                                          fill_value=0)
    counts_sd = ns[ns.sharp_detected == 1].groupby(['category_name', 'shape']).size().unstack(
        fill_value=0).reindex(columns=['V', 'H'], fill_value=0)
    cc = pd.DataFrame({'n_V_all': counts.V, 'n_H_all': counts.H}).join(
        pd.DataFrame({'n_V_sharp_detected': counts_sd.V, 'n_H_sharp_detected': counts_sd.H})).fillna(0).astype(int)
    cc['min_side_sharp_detected'] = cc[['n_V_sharp_detected', 'n_H_sharp_detected']].min(axis=1)
    cc = cc.sort_values('min_side_sharp_detected', ascending=False)
    cc.to_csv(os.path.join(ST, 'flip_class_counts.csv'))

    bal, out = [], []
    for pop in ['sharp_detected', 'all_gt']:
        base = obj if pop == 'all_gt' else obj[obj.sharp_detected == 1]
        for cat in cc.index:
            v = base[(base.category_name == cat) & (base['shape'] == 'V')].reset_index()
            h = base[(base.category_name == cat) & (base['shape'] == 'H')].reset_index()
            if min(len(v), len(h)) < 3:
                continue
            pairs = match(v, h, np.random.default_rng(0))
            vid = [p[0] for p in pairs]
            hid = [p[1] for p in pairs]
            bal.append(dict(population=pop, category=cat, n_V=len(v), n_H=len(h), n_pairs=len(pairs),
                            smd_log2_area_before=smd(v.log2_area, h.log2_area),
                            smd_log2_area_after=smd(obj.loc[vid, 'log2_area'], obj.loc[hid, 'log2_area'])
                            if len(pairs) > 1 else np.nan,
                            mean_log2_area_V_after=obj.loc[vid, 'log2_area'].mean() if pairs else np.nan,
                            mean_log2_area_H_after=obj.loc[hid, 'log2_area'].mean() if pairs else np.nan,
                            analysed=len(pairs) >= MIN_PAIRS))
            if len(pairs) < MIN_PAIRS:
                continue
            for tag in TAGS:
                for L in LENGTHS:
                    k0, k9 = (tag, cond_name(0, L)), (tag, cond_name(90, L))
                    if k0 not in det.columns or k9 not in det.columns:
                        continue
                    res = {}
                    for side, ids in (('V', vid), ('H', hid)):
                        ix = np.searchsorted(imgs, obj.loc[ids, 'image_id'].to_numpy())
                        cnt = np.bincount(ix, minlength=len(imgs)).astype(float)
                        d = (det.loc[ids, k0] - det.loc[ids, k9]).to_numpy()
                        s0 = np.bincount(ix, weights=det.loc[ids, k0].to_numpy(), minlength=len(imgs))
                        s9 = np.bincount(ix, weights=det.loc[ids, k9].to_numpy(), minlength=len(imgs))
                        res[side] = (d.mean(), (W @ (s0 - s9)) / (W @ cnt), s0.sum() / cnt.sum(),
                                     s9.sum() / cnt.sum())
                    fl = res['H'][1] - res['V'][1]
                    lo, hi = ci(fl)
                    vlo, vhi = ci(res['V'][1])
                    hlo, hhi = ci(res['H'][1])
                    out.append(dict(population=pop, category=cat, method=tag, blur_length=L, n_pairs=len(pairs),
                                    R0_V=res['V'][2], R90_V=res['V'][3], dR_V=res['V'][0], dR_V_ci_lo=vlo,
                                    dR_V_ci_hi=vhi, R0_H=res['H'][2], R90_H=res['H'][3], dR_H=res['H'][0],
                                    dR_H_ci_lo=hlo, dR_H_ci_hi=hhi, flip=res['H'][0] - res['V'][0], flip_ci_lo=lo,
                                    flip_ci_hi=hi, flip_p_boot=p_two_sided(fl), verdict=verdict(lo, hi, +1)))
    pd.DataFrame(bal).to_csv(os.path.join(ST, 'flip_matching_balance.csv'), index=False, float_format='%.6g')
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(ST, 'flip_within_class.csv'), index=False, float_format='%.6g')
    if len(out):
        print(out[(out.blur_length == 21)][['population', 'category', 'method', 'n_pairs', 'dR_V', 'dR_H', 'flip',
                                            'flip_ci_lo', 'flip_ci_hi', 'verdict']].to_string(index=False))


if __name__ == '__main__':
    main()
