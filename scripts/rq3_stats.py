"""RQ3 STEP 6 + STEP 8: hypothesis tests, size/class control and the relative-blur-length (RBL) models.

Primary tests (fixed in this script on 2026-12-20 while the full inference was still running; at that point
only the 21 px 0 deg runs had been looked at, in the pipeline test). Holm correction is applied over this family.
  P1  H1  interaction contrast I = dR(horizontal-type: H + EH) - dR(vertical-type: EV + V), dR = R_0 - R_90,
          blurred input, L = 21, all GT.  H1 predicts I > 0 (dR < 0 for tall objects, dR > 0 for wide objects).
  P2  H1/H2  GLM (logit) detected ~ v90 * log2AR + log2 area + category, cluster-robust SE by image,
          blurred, L = 21, rows = 0 deg and 90 deg.  H1/H2 predict the v90:log2AR coefficient < 0.
  P3  H3  |I_blur| - |I_restored| (paired, same objects), L = 21, all GT, each restorer. H3 predicts > 0.
  P4  H5  out-of-fold log loss of model B (log2 RBL) minus model B_iso (log2 L/sqrt(WH), the same relative length
          without direction), sharp-detected objects, blurred input, all 12 conditions. H5-with-direction predicts < 0.
Everything else (other lengths, size strata, categories, models, confidence) is reported as exploratory.

Bootstrap: image-clustered (multinomial image weights, B = 2000, seed 0), percentile 95% CI, two-sided bootstrap p.
Verdict per test: 'consistent' = CI excludes 0 with the predicted sign; 'opposite' = CI excludes 0 with the other
sign; 'inconclusive' = CI includes 0.  A p-value is not an effect size: estimates are in recall points (x100 = pp).
Output: experiments/rq3/statistics/*.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import ANGLES, LENGTHS, OUT, cond_name  # noqa: E402
from rq3_metrics import boot_weights, ci, p_two_sided, per_image  # noqa: E402

ST = os.path.join(OUT, 'statistics')
TAGS = ['none', 'v2_mobilenet', 'v2_inception']
RESTORERS = ['v2_mobilenet', 'v2_inception']
VTYPE = ['extreme_vertical', 'vertical']
HTYPE = ['horizontal', 'extreme_horizontal']


def verdict(lo, hi, sign):
    if lo > 0:
        return 'consistent' if sign > 0 else 'opposite'
    if hi < 0:
        return 'consistent' if sign < 0 else 'opposite'
    return 'inconclusive'


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


class Recall:
    """Recall point estimates and bootstrap replicates for any object mask and run."""

    def __init__(self, df):
        self.obj = df.drop_duplicates('annotation_id').set_index('annotation_id').sort_index()
        piv = df.pivot_table(index='annotation_id', columns=['method', 'condition'], values='detected').sort_index()
        self.det = {k: piv[k].to_numpy() for k in piv.columns}
        self.imgs = np.sort(self.obj.image_id.unique())
        self.n_img = len(self.imgs)
        self.idx = np.searchsorted(self.imgs, self.obj.image_id.to_numpy())
        self.W = boot_weights(self.n_img)
        self.cache = {}

    def mask(self, pop, groups=None, sizes=None, cats=None):
        o = self.obj
        m = np.ones(len(o), bool) if pop == 'all_gt' else (o.sharp_detected.to_numpy() == 1)
        if groups is not None:
            m &= o.aspect_ratio_group.isin(groups).to_numpy()
        if sizes is not None:
            m &= o.object_size_group.isin(sizes).to_numpy()
        if cats is not None:
            m &= o.category_name.isin(cats).to_numpy()
        return m

    def rec(self, m, run):
        key = (m.tobytes(), run)
        if key not in self.cache:
            v = self.det[run][m][:, None]
            sn = per_image(v, self.idx[m], self.n_img)[:, 0]
            sd = per_image(np.ones_like(v), self.idx[m], self.n_img)[:, 0]
            with np.errstate(invalid='ignore', divide='ignore'):
                self.cache[key] = (sn.sum() / sd.sum(), (self.W @ sn) / (self.W @ sd), int(m.sum()))
        return self.cache[key]

    def dR(self, m, tag, L, a=0, b=90):
        p0, r0, n = self.rec(m, (tag, cond_name(a, L)))
        p9, r9, _ = self.rec(m, (tag, cond_name(b, L)))
        return p0 - p9, r0 - r9, n

    def has(self, tag, L, angles=(0, 90)):
        return all((tag, cond_name(a, L)) in self.det for a in angles)


def contrasts(R):
    """H1/H2/H3 contrasts for every population, method, length, plus size strata (exploratory)."""
    rows = []

    def add(test, hyp, pop, tag, L, est, reps, sign, n, size='all', note=''):
        lo, hi = ci(reps)
        rows.append(dict(test=test, hypothesis=hyp, population=pop, method=tag, blur_length=L, size_stratum=size,
                         estimate=est, ci_lo=lo, ci_hi=hi, p_boot=p_two_sided(reps), predicted_sign=sign,
                         verdict=verdict(lo, hi, sign), n_objects=n, note=note))

    for pop in ['all_gt', 'sharp_detected']:
        for L in LENGTHS:
            for size in ['all', 'small', 'medium', 'large']:
                sz = None if size == 'all' else [size]
                for tag in TAGS:
                    if not R.has(tag, L):
                        continue
                    dv, rv, nv = R.dR(R.mask(pop, VTYPE, sz), tag, L)
                    dh, rh, nh = R.dR(R.mask(pop, HTYPE, sz), tag, L)
                    add('dR_vertical_type', 'H1', pop, tag, L, dv, rv, -1, nv, size, 'R_0 - R_90 for EV + V')
                    add('dR_horizontal_type', 'H1', pop, tag, L, dh, rh, +1, nh, size, 'R_0 - R_90 for H + EH')
                    add('I_interaction', 'H1', pop, tag, L, dh - dv, rh - rv, +1, nv + nh, size,
                        'dR(H+EH) - dR(EV+V)')
                    if size == 'all':
                        d = {g: R.dR(R.mask(pop, [g]), tag, L) for g in VTYPE + HTYPE}
                        add('H2_vertical_side', 'H2', pop, tag, L, d['extreme_vertical'][0] - d['vertical'][0],
                            d['extreme_vertical'][1] - d['vertical'][1], -1,
                            d['extreme_vertical'][2] + d['vertical'][2], size, 'dR(EV) - dR(V)')
                        add('H2_horizontal_side', 'H2', pop, tag, L,
                            d['extreme_horizontal'][0] - d['horizontal'][0],
                            d['extreme_horizontal'][1] - d['horizontal'][1], +1,
                            d['extreme_horizontal'][2] + d['horizontal'][2], size, 'dR(EH) - dR(H)')
                        # 45 vs 135: same RBL for every axis-aligned box -> negative control, expected ~0
                        if R.has(tag, L, (45, 135)):
                            m = R.mask(pop)
                            e, r, n = R.dR(m, tag, L, 45, 135)
                            add('diag_control_45_minus_135', 'control', pop, tag, L, e, r, 0, n, size,
                                'expected 0: 45 and 135 deg have identical RBL for axis-aligned boxes')
                for t in RESTORERS:
                    if not (R.has('none', L) and R.has(t, L)):
                        continue
                    vb, rvb, nv = R.dR(R.mask(pop, VTYPE, sz), 'none', L)
                    hb, rhb, nh = R.dR(R.mask(pop, HTYPE, sz), 'none', L)
                    vr, rvr, _ = R.dR(R.mask(pop, VTYPE, sz), t, L)
                    hr, rhr, _ = R.dR(R.mask(pop, HTYPE, sz), t, L)
                    add('H3_absI_blur_minus_absI_restored', 'H3', pop, t, L, abs(hb - vb) - abs(hr - vr),
                        np.abs(rhb - rvb) - np.abs(rhr - rvr), +1, nv + nh, size,
                        '|I| blurred - |I| restored (same objects)')
                    gb = R.dR(R.mask(pop, sizes=sz), 'none', L)
                    gr = R.dR(R.mask(pop, sizes=sz), t, L)
                    add('H3_overall_G_reduction', 'H3', pop, t, L, abs(gb[0]) - abs(gr[0]),
                        np.abs(gb[1]) - np.abs(gr[1]), +1, gb[2], size, '|dR| all objects: blurred - restored')
    return pd.DataFrame(rows)


def glm_models(df):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    out, three = [], []
    cats = df.drop_duplicates('annotation_id').category_name.value_counts()
    big = set(cats[cats >= 30].index)
    df = df.assign(cat=np.where(df.category_name.isin(big), df.category_name, 'other'),
                   v90=(df.blur_angle == 90).astype(int), log2ar=df.log_aspect_ratio)
    d0 = df[df.blur_angle.isin([0, 90])]
    for pop in ['all_gt', 'sharp_detected']:
        dp = d0 if pop == 'all_gt' else d0[d0.sharp_detected == 1]
        for L in LENGTHS:
            for tag in TAGS:
                d = dp[(dp.method == tag) & (dp.blur_length == L)]
                if d.blur_angle.nunique() < 2:
                    continue
                for spec, f in [('controlled', 'detected ~ v90 * log2ar + log2_area + C(cat)'),
                                ('person_only', 'detected ~ v90 * log2ar + log2_area')]:
                    dd = d if spec == 'controlled' else d[d.category_name == 'person']
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        try:
                            m = smf.glm(f, dd, family=sm.families.Binomial()).fit(
                                cov_type='cluster', cov_kwds={'groups': dd.image_id.to_numpy()})
                        except Exception as e:  # noqa: BLE001
                            out.append(dict(population=pop, method=tag, blur_length=L, spec=spec, error=str(e)))
                            continue
                    for term in ['v90', 'log2ar', 'v90:log2ar', 'log2_area']:
                        lo, hi = m.conf_int().loc[term]
                        out.append(dict(population=pop, method=tag, blur_length=L, spec=spec, term=term,
                                        coef=m.params[term], se_cluster=m.bse[term], ci_lo=lo, ci_hi=hi,
                                        p=m.pvalues[term], odds_ratio=np.exp(m.params[term]), n_rows=int(m.nobs),
                                        n_images=dd.image_id.nunique(), n_events=int(dd.detected.sum()),
                                        formula=f, verdict=verdict(lo, hi, -1) if term == 'v90:log2ar' else ''))
            # H3 in one model: does restoration change the direction x AR interaction?
            d = dp[dp.blur_length == L]
            if d.groupby('method').blur_angle.nunique().reindex(TAGS).fillna(0).min() < 2:
                continue
            f = ("detected ~ v90 * log2ar * C(method, Treatment('none')) + log2_area * C(method, Treatment('none'))"
                 " + C(cat)")
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = smf.glm(f, d, family=sm.families.Binomial()).fit(cov_type='cluster',
                                                                     cov_kwds={'groups': d.image_id.to_numpy()})
            for term in m.params.index:
                if 'v90' in term:
                    lo, hi = m.conf_int().loc[term]
                    three.append(dict(population=pop, blur_length=L, term=term, coef=m.params[term],
                                      se_cluster=m.bse[term], ci_lo=lo, ci_hi=hi, p=m.pvalues[term],
                                      n_rows=int(m.nobs), n_images=d.image_id.nunique(), formula=f))
    return pd.DataFrame(out), pd.DataFrame(three)


MODELS = {  # name -> (numeric features, categorical features, interaction log2AR x angle)
    'M0_intercept': ([], [], False),
    'A_abs_length': (['log2_L'], [], False),
    'A2_abs_length_plus_area': (['log2_L', 'log2_area'], [], False),
    'S_area_only': (['log2_area'], [], False),
    'B_iso_rel_length_no_direction': (['log2_rbl_iso'], [], False),
    'B_rbl': (['log2_rbl'], [], False),
    'B2_rbl_plus_area': (['log2_rbl', 'log2_area'], [], False),
    'B3_rbl_plus_iso': (['log2_rbl', 'log2_rbl_iso'], [], False),
    'C_noint_full_without_direction_x_AR': (['log2_L', 'log2_area', 'log2ar'], ['angle', 'cat'], False),
    'C_full': (['log2_L', 'log2_area', 'log2ar'], ['angle', 'cat'], True),
    'C_full_plus_rbl': (['log2_L', 'log2_area', 'log2ar', 'log2_rbl'], ['angle', 'cat'], True),
}


def design(d, num, cat, inter):
    X = d[num].copy() if num else pd.DataFrame(index=d.index)
    for c in cat:
        X = X.join(pd.get_dummies(d[c].astype(str), prefix=c, drop_first=False).astype(float))
    if inter:
        for a in (45, 90, 135):
            X[f'log2ar_x_angle{a}'] = d.log2ar * (d.blur_angle == a)
    return X


def rbl_models(df):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    cats = df.drop_duplicates('annotation_id').category_name.value_counts()
    big = set(cats[cats >= 30].index)
    df = df.assign(cat=np.where(df.category_name.isin(big), df.category_name, 'other'), angle=df.blur_angle,
                   log2ar=df.log_aspect_ratio, log2_L=np.log2(df.blur_length),
                   log2_rbl_iso=np.log2(df.blur_length / np.sqrt(df.bbox_width * df.bbox_height)),
                   failure=1 - df.detected)
    rows, oof_store = [], {}
    for pop in ['sharp_detected', 'all_gt']:
        for tag in TAGS:
            d = df[df.method == tag]
            d = d if pop == 'all_gt' else d[d.sharp_detected == 1]
            d = d.reset_index(drop=True)
            if d.condition.nunique() < 12:
                continue
            y = d.failure.to_numpy()
            groups = d.image_id.to_numpy()
            folds = list(GroupKFold(n_splits=5).split(d, y, groups))
            for name, (num, cat, inter) in MODELS.items():
                X = design(d, num, cat, inter)
                oof = np.zeros(len(d))
                aucs, lls = [], []
                for tr, te in folds:
                    if X.shape[1] == 0:
                        p = np.full(len(te), y[tr].mean())
                    else:
                        sc = StandardScaler().fit(X.iloc[tr])
                        clf = LogisticRegression(C=1e4, max_iter=5000).fit(sc.transform(X.iloc[tr]), y[tr])
                        p = clf.predict_proba(sc.transform(X.iloc[te]))[:, 1]
                    p = np.clip(p, 1e-6, 1 - 1e-6)
                    oof[te] = p
                    aucs.append(roc_auc_score(y[te], p) if X.shape[1] else 0.5)
                    lls.append(log_loss(y[te], p, labels=[0, 1]))
                oof_store[(pop, tag, name)] = (oof, y, groups)
                rows.append(dict(population=pop, method=tag, model=name, features=' + '.join(
                    num + [f'C({c})' for c in cat] + (['log2AR x C(angle)'] if inter else [])),
                    cv='GroupKFold(5) by image_id', auc_mean=np.mean(aucs), auc_sd=np.std(aucs, ddof=1),
                    logloss_mean=np.mean(lls), logloss_sd=np.std(lls, ddof=1),
                    oof_auc=roc_auc_score(y, oof) if X.shape[1] else 0.5, oof_logloss=log_loss(y, oof),
                    n_rows=len(d), n_objects=d.annotation_id.nunique(), n_images=d.image_id.nunique(),
                    n_failures=int(y.sum())))
    # paired model differences on the out-of-fold per-row log loss, image-clustered bootstrap
    pairs = [('B_rbl', 'A_abs_length'), ('B_rbl', 'B_iso_rel_length_no_direction'), ('B_rbl', 'S_area_only'),
             ('B2_rbl_plus_area', 'A2_abs_length_plus_area'), ('B3_rbl_plus_iso', 'B_iso_rel_length_no_direction'),
             ('C_full', 'C_noint_full_without_direction_x_AR'), ('C_full_plus_rbl', 'C_full'),
             ('C_full', 'B_rbl')]
    diffs = []
    for (pop, tag, name), (oof, y, groups) in oof_store.items():
        if name != 'M0_intercept':
            continue
        imgs = np.unique(groups)
        idx = np.searchsorted(imgs, groups)
        W = boot_weights(len(imgs), seed=1)
        cnt = np.bincount(idx, minlength=len(imgs)).astype(float)
        for a, b in pairs:
            la = oof_store[(pop, tag, a)][0]
            lb = oof_store[(pop, tag, b)][0]
            ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))  # noqa: E731
            dl = ll(la) - ll(lb)
            s = np.bincount(idx, weights=dl, minlength=len(imgs))
            reps = (W @ s) / (W @ cnt)
            lo, hi = np.percentile(reps, [2.5, 97.5])
            diffs.append(dict(population=pop, method=tag, model_a=a, model_b=b, logloss_a_minus_b=dl.mean(),
                              ci_lo=lo, ci_hi=hi, p_boot=p_two_sided(reps), better=a if hi < 0 else (
                                  b if lo > 0 else 'no clear difference'), n_rows=len(y)))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def binned_failure(df):
    """Failure rate (sharp-detected objects) vs log2 RBL bins, per angle and method; and vs absolute L."""
    W_cache = {}
    rows = []
    d = df[df.sharp_detected == 1].copy()
    edges = np.arange(-6.0, 3.01, 1.0)
    d['rbl_bin'] = pd.cut(np.log2(d.rbl), np.r_[-np.inf, edges[1:-1], np.inf])
    d['rbl_iso_bin'] = pd.cut(np.log2(d.blur_length / np.sqrt(d.bbox_width * d.bbox_height)),
                              np.r_[-np.inf, edges[1:-1], np.inf])
    imgs = np.sort(df.image_id.unique())
    W = W_cache.setdefault('w', boot_weights(len(imgs), seed=2))
    groups = []
    for key in ('rbl_bin', 'rbl_iso_bin', 'blur_length'):
        groups += [((t, key, b, a), g) for (t, b, a), g in d.groupby(['method', key, 'blur_angle'], observed=True)]
    for (tag, key, val, ang), g in groups:
        idx = np.searchsorted(imgs, g.image_id.to_numpy())
        f = 1 - g.detected.to_numpy()
        sn = np.bincount(idx, weights=f, minlength=len(imgs))
        sd = np.bincount(idx, minlength=len(imgs)).astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            reps = (W @ sn) / (W @ sd)
        lo, hi = np.nanpercentile(reps, [2.5, 97.5])
        if key in ('rbl_bin', 'rbl_iso_bin'):
            lo_e, hi_e = val.left, val.right
            centre = (lo_e + 0.5 if hi_e == np.inf else (hi_e - 0.5 if lo_e == -np.inf else (lo_e + hi_e) / 2))
            label = str(val)
        else:
            centre, label = float(val), str(val)
        rows.append(dict(method=tag, x=key, bin=label, x_centre=centre, blur_angle=ang, failure_rate=f.mean(),
                         ci_lo=lo, ci_hi=hi, n_objects=len(g), n_images=g.image_id.nunique(),
                         mean_log2_rbl=np.log2(g.rbl).mean()))
    return pd.DataFrame(rows)


def confidence(df):
    """Continuous outcome for sharp-detected objects: best same-class confidence at IoU >= 0.5 (0 if none)."""
    rows = []
    d = df[df.sharp_detected == 1]
    imgs = np.sort(df.image_id.unique())
    W = boot_weights(len(imgs), seed=3)
    for (tag, L, grp), g in d.groupby(['method', 'blur_length', 'aspect_ratio_group']):
        piv = g.pivot_table(index=['annotation_id', 'image_id'], columns='blur_angle', values='best_conf_iou50')
        if not {0, 90}.issubset(piv.columns):
            continue
        img = np.searchsorted(imgs, piv.index.get_level_values('image_id').to_numpy())
        cnt = np.bincount(img, minlength=len(imgs)).astype(float)
        out = dict(method=tag, blur_length=L, aspect_ratio_group=grp, n_objects=len(piv))
        for a in [c for c in ANGLES if c in piv.columns]:
            out[f'mean_conf_{a}'] = piv[a].mean()
        diff = (piv[0] - piv[90]).to_numpy()
        reps = (W @ np.bincount(img, weights=diff, minlength=len(imgs))) / (W @ cnt)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        out.update(conf_0_minus_90=diff.mean(), ci_lo=lo, ci_hi=hi, p_boot=p_two_sided(reps))
        rows.append(out)
    return pd.DataFrame(rows)


def main():
    os.makedirs(ST, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT, 'object_level', 'object_level.csv'), low_memory=False)
    R = Recall(df)
    con = contrasts(R)
    con.to_csv(os.path.join(ST, 'contrasts.csv'), index=False, float_format='%.6g')
    glm, three = glm_models(df)
    glm.to_csv(os.path.join(ST, 'glm_direction_x_ar.csv'), index=False, float_format='%.6g')
    three.to_csv(os.path.join(ST, 'glm_threeway_restoration.csv'), index=False, float_format='%.6g')
    binned_failure(df).to_csv(os.path.join(ST, 'failure_by_rbl_and_length.csv'), index=False, float_format='%.6g')
    confidence(df).to_csv(os.path.join(ST, 'confidence_direction.csv'), index=False, float_format='%.6g')
    complete = df.condition.nunique() == 12 and df.method.nunique() == 3
    if complete:
        models, diffs = rbl_models(df)
        models.to_csv(os.path.join(ST, 'rbl_models.csv'), index=False, float_format='%.6g')
        diffs.to_csv(os.path.join(ST, 'rbl_model_differences.csv'), index=False, float_format='%.6g')
    # primary family
    prim = []
    sel = lambda **k: con.loc[np.logical_and.reduce([con[a] == b for a, b in k.items()])]  # noqa: E731
    r = sel(test='I_interaction', population='all_gt', method='none', blur_length=21, size_stratum='all')
    if len(r):
        r = r.iloc[0]
        prim.append(dict(id='P1', hypothesis='H1', description='I = dR(H+EH) - dR(EV+V), blurred, 21 px, all GT',
                         estimate=r.estimate, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=r.p_boot, p_kind='bootstrap',
                         predicted_sign='+', verdict=r.verdict, n=r.n_objects))
    g = glm[(glm.get('term') == 'v90:log2ar') & (glm.population == 'all_gt') & (glm.method == 'none') &
            (glm.blur_length == 21) & (glm.spec == 'controlled')] if 'term' in glm else glm.iloc[0:0]
    if len(g):
        g = g.iloc[0]
        prim.append(dict(id='P2', hypothesis='H1/H2', description='GLM v90:log2AR coefficient (log-odds per log2 AR'
                         ' unit), blurred, 21 px, all GT, + log2 area + category, cluster-robust SE',
                         estimate=g.coef, ci_lo=g.ci_lo, ci_hi=g.ci_hi, p=g.p, p_kind='Wald (cluster)',
                         predicted_sign='-', verdict=g.verdict, n=g.n_rows))
    for t in RESTORERS:
        r = sel(test='H3_absI_blur_minus_absI_restored', population='all_gt', method=t, blur_length=21,
                size_stratum='all')
        if len(r):
            r = r.iloc[0]
            prim.append(dict(id=f'P3_{t}', hypothesis='H3', description=f'|I_blur| - |I_{t}|, 21 px, all GT',
                             estimate=r.estimate, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p=r.p_boot, p_kind='bootstrap',
                             predicted_sign='+', verdict=r.verdict, n=r.n_objects))
    if complete:
        r = diffs[(diffs.population == 'sharp_detected') & (diffs.method == 'none') & (diffs.model_a == 'B_rbl') &
                  (diffs.model_b == 'B_iso_rel_length_no_direction')].iloc[0]
        prim.append(dict(id='P4', hypothesis='H5', description='OOF log loss B(RBL) - B_iso(L/sqrt(WH)), '
                         'sharp-detected, blurred, 12 conditions', estimate=r.logloss_a_minus_b, ci_lo=r.ci_lo,
                         ci_hi=r.ci_hi, p=r.p_boot, p_kind='bootstrap', predicted_sign='-',
                         verdict=verdict(r.ci_lo, r.ci_hi, -1), n=r.n_rows))
    prim = pd.DataFrame(prim)
    if len(prim):
        prim['p_holm'] = holm(prim.p.to_numpy())
    prim.to_csv(os.path.join(ST, 'primary_tests.csv'), index=False, float_format='%.6g')
    print(prim.to_string(index=False))


if __name__ == '__main__':
    main()
