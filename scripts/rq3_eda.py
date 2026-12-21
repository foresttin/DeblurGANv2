"""RQ3 step 1: object-level EDA of the 1000 eval images (no model inference; sharp detections are reused from the
question-1 run, experiments/eval/detections/none__sharp.json, same YOLO11n settings).

Outputs (experiments/rq3/eda/)
  objects.csv                  one row per annotation (crowd included and flagged) + sharp detection result
  summary.json                 headline counts
  ar_group_summary.csv         objects / images / sharp recall per aspect-ratio group (non-crowd)
  size_x_ar.csv                counts and sharp recall per (size group, AR group)
  class_x_ar.csv               per class: counts per AR group, median log2 AR, sharp recall
  class_ar_bias.json           chi-square test of class x AR group (classes with >= 30 objects) + Cramér's V
  flip_candidates.csv          classes with both vertical-type (AR<0.8) and horizontal-type (AR>1.25) objects,
                               counts overall and among sharp-detected objects, and inside shared size bins
  fig1_log_ar_hist.{png,svg}   Figure 1
  fig_eda_class_ar.{png,svg}   log2 AR distribution of the most frequent classes
  representative/<class>.png   sample crops (vertical-type vs horizontal-type) for visual checking
Usage: python scripts/rq3_eda.py
"""
import json
import os
import sys

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rq3_common import (AR_GROUPS, AR_SHORT, DATA, INK, INK2, OUT, SHARP_DETS, SIZE_GROUPS, load_coco,  # noqa: E402
                        load_dets, match_objects, objects_table, savefig, style)

PRIORITY = ['person', 'bus', 'car', 'bottle', 'traffic light', 'train', 'bicycle']
E = os.path.join(OUT, 'eda')


def main():
    os.makedirs(os.path.join(E, 'representative'), exist_ok=True)
    coco = load_coco()
    df = objects_table(coco)
    m = match_objects(coco, load_dets(SHARP_DETS))
    df['sharp_detected'] = df.annotation_id.map(lambda a: m[a][0] if a in m else np.nan)
    df['sharp_iou'] = df.annotation_id.map(lambda a: m[a][1] if a in m else np.nan)
    df['sharp_conf'] = df.annotation_id.map(lambda a: m[a][2] if a in m else np.nan)
    df['sharp_best_conf_iou50'] = df.annotation_id.map(lambda a: m[a][3] if a in m else np.nan)
    df.to_csv(os.path.join(E, 'objects.csv'), index=False)

    v = df[df.iscrowd == 0].copy()
    zero = v[(v.bbox_width <= 0) | (v.bbox_height <= 0)]
    tiny = v[(v.bbox_width < 2) | (v.bbox_height < 2)]
    summ = dict(n_annotations=len(df), n_crowd=int(df.iscrowd.sum()), n_valid=len(v),
                n_images=int(df.image_id.nunique()), n_images_with_valid=int(v.image_id.nunique()),
                n_zero_size_bbox=len(zero), n_bbox_side_below_2px=len(tiny),
                n_classes=int(v.category_name.nunique()),
                sharp_detected=int(v.sharp_detected.sum()), sharp_recall=float(v.sharp_detected.mean()),
                log2_ar_mean=float(v.log_aspect_ratio.mean()), log2_ar_median=float(v.log_aspect_ratio.median()),
                log2_ar_q05=float(v.log_aspect_ratio.quantile(.05)), log2_ar_q95=float(v.log_aspect_ratio.quantile(.95)))
    json.dump(summ, open(os.path.join(E, 'summary.json'), 'w'), indent=1)

    g = v.groupby('aspect_ratio_group').agg(n_objects=('annotation_id', 'size'), n_images=('image_id', 'nunique'),
                                            n_classes=('category_name', 'nunique'),
                                            sharp_detected=('sharp_detected', 'sum'),
                                            sharp_recall=('sharp_detected', 'mean'),
                                            median_bbox_area=('bbox_area', 'median')).reindex(AR_GROUPS)
    g['share'] = g.n_objects / len(v)
    g.to_csv(os.path.join(E, 'ar_group_summary.csv'))

    sx = v.groupby(['object_size_group', 'aspect_ratio_group']).agg(
        n_objects=('annotation_id', 'size'), sharp_recall=('sharp_detected', 'mean')).reset_index()
    sx.to_csv(os.path.join(E, 'size_x_ar.csv'), index=False)

    ct = pd.crosstab(v.category_name, v.aspect_ratio_group).reindex(columns=AR_GROUPS, fill_value=0)
    ct['n'] = ct.sum(axis=1)
    ct['median_log2_ar'] = v.groupby('category_name').log_aspect_ratio.median()
    ct['n_vertical_type'] = ct.extreme_vertical + ct.vertical
    ct['n_horizontal_type'] = ct.horizontal + ct.extreme_horizontal
    ct['sharp_recall'] = v.groupby('category_name').sharp_detected.mean()
    ct = ct.sort_values('n', ascending=False)
    ct.to_csv(os.path.join(E, 'class_x_ar.csv'))

    big = ct[ct.n >= 30].index
    tab = pd.crosstab(v[v.category_name.isin(big)].category_name, v[v.category_name.isin(big)].aspect_ratio_group)
    chi2, p, dof, exp = chi2_contingency(tab)
    cv = float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))
    json.dump(dict(classes=len(big), n_objects=int(tab.values.sum()), chi2=float(chi2), dof=int(dof), p=float(p),
                   cramers_v=cv, min_expected=float(exp.min()), share_cells_expected_below_5=float((exp < 5).mean()),
                   note='Objects are clustered in images (not independent), so the p value is only indicative; '
                        "Cramér's V is the effect size."),
              open(os.path.join(E, 'class_ar_bias.json'), 'w'), indent=1)

    # flip candidates: vertical-type (AR<0.8) vs horizontal-type (AR>1.25) inside one class
    v['shape'] = np.where(v.aspect_ratio < 0.8, 'vertical_type', np.where(v.aspect_ratio > 1.25, 'horizontal_type', 'square'))
    v['log_area_bin'] = pd.cut(np.log2(v.bbox_area.clip(lower=1)), bins=np.arange(0, 22, 2))
    rows = []
    for c, d in v.groupby('category_name'):
        nv, nh = int((d['shape'] == 'vertical_type').sum()), int((d['shape'] == 'horizontal_type').sum())
        sd = d[d.sharp_detected == 1]
        sv, sh = int((sd['shape'] == 'vertical_type').sum()), int((sd['shape'] == 'horizontal_type').sum())
        # objects in area bins that hold both shapes (size-matched comparison is possible there)
        both = d.groupby('log_area_bin', observed=True)['shape'].agg(lambda s: {'vertical_type', 'horizontal_type'} <= set(s))
        bins = both[both].index
        dm = d[d.log_area_bin.isin(bins)]
        rows.append(dict(category_name=c, n=len(d), n_vertical_type=nv, n_horizontal_type=nh,
                         sharp_det_vertical_type=sv, sharp_det_horizontal_type=sh,
                         n_area_bins_with_both=len(bins),
                         size_matched_vertical=int((dm['shape'] == 'vertical_type').sum()),
                         size_matched_horizontal=int((dm['shape'] == 'horizontal_type').sum()),
                         min_side_sharp_detected=min(sv, sh)))
    fc = pd.DataFrame(rows).sort_values('min_side_sharp_detected', ascending=False)
    fc.to_csv(os.path.join(E, 'flip_candidates.csv'), index=False)

    # Figure 1
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=100)
    x = v.log_aspect_ratio.clip(-5, 5)
    ax.hist(x, bins=np.arange(-5, 5.01, 0.2), color='#5a7d9a', edgecolor='white', lw=0.4)
    for b, lab in ((np.log2(0.5), 'AR=0.5'), (np.log2(0.8), '0.8'), (np.log2(1.25), '1.25'), (1.0, '2.0')):
        ax.axvline(b, color=INK2, ls='--', lw=1)
        ax.text(b, ax.get_ylim()[1] * 0.98, lab, rotation=90, va='top', ha='right', fontsize=8, color=INK2)
    ax.set_xlabel('log2(aspect ratio) = log2(width / height)   (values beyond ±5 are clipped)')
    ax.set_ylabel('object count')
    style(ax, f'Figure 1. Aspect ratio of the {len(v):,} non-crowd GT objects (1000 COCO eval images)')
    ax.text(0.01, 0.97, '← taller than wide', transform=ax.transAxes, fontsize=9, color=INK2, va='top')
    ax.text(0.99, 0.97, 'wider than tall →', transform=ax.transAxes, fontsize=9, color=INK2, va='top', ha='right')
    fig.tight_layout()
    savefig(fig, os.path.join(E, 'fig1_log_ar_hist'))
    plt.close(fig)

    # class distribution figure (top 15 classes by count)
    top = ct.index[:15]
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=100)
    data = [v[v.category_name == c].log_aspect_ratio.clip(-5, 5).values for c in top]
    ax.boxplot(data, vert=False, tick_labels=[f'{c} (n={ct.loc[c, "n"]})' for c in top], showfliers=False,
               medianprops=dict(color='#f47230', lw=2), boxprops=dict(color=INK2), whiskerprops=dict(color=INK2),
               capprops=dict(color=INK2))
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel('log2(aspect ratio)   (box: quartiles, whiskers: 1.5 IQR, outliers hidden)')
    style(ax, 'Aspect ratio by class, 15 most frequent classes')
    ax.grid(True, axis='x', color='#e6e6e6')
    fig.tight_layout()
    savefig(fig, os.path.join(E, 'fig_eda_class_ar'))
    plt.close(fig)

    # representative crops for visual checking (no claim about pose / viewpoint is made from AR alone)
    files = {im['id']: os.path.splitext(im['file_name'])[0] + '.png' for im in coco.dataset['images']}
    extra = [c for c in fc.category_name[:12] if c not in PRIORITY]
    rng = np.random.default_rng(0)
    for c in PRIORITY + extra[:5]:
        d = v[(v.category_name == c) & (v.bbox_area >= 32 * 32)]
        picks = []
        for sh in ('vertical_type', 'horizontal_type'):
            s = d[d['shape'] == sh]
            picks.append(s.iloc[rng.permutation(len(s))[:6]] if len(s) else s)
        fig, axes = plt.subplots(2, 6, figsize=(13, 4.8), dpi=100)
        for r, (sh, s) in enumerate(zip(('vertical-type (AR<0.8)', 'horizontal-type (AR>1.25)'), picks)):
            for k in range(6):
                ax = axes[r, k]
                ax.axis('off')
                if k < len(s):
                    o = s.iloc[k]
                    im = cv2.cvtColor(cv2.imread(os.path.join(DATA, 'sharp', files[o.image_id])), cv2.COLOR_BGR2RGB)
                    x0, y0, w, h = o.bbox_x, o.bbox_y, o.bbox_width, o.bbox_height
                    pad = 0.25 * max(w, h)
                    X0, Y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
                    X1, Y1 = int(min(im.shape[1], x0 + w + pad)), int(min(im.shape[0], y0 + h + pad))
                    ax.imshow(im[Y0:Y1, X0:X1])
                    ax.add_patch(plt.Rectangle((x0 - X0, y0 - Y0), w, h, fill=False, ec='#ffd200', lw=2))
                    ax.set_title(f'id {o.image_id}\nAR {o.aspect_ratio:.2f}, '
                                 f'{"det" if o.sharp_detected == 1 else "miss"} (sharp)', fontsize=8, color=INK)
                if k == 0:
                    ax.text(-0.08, 0.5, sh, transform=ax.transAxes, rotation=90, va='center', ha='right', fontsize=9)
        n_v, n_h = len(picks[0]), len(picks[1])
        fig.suptitle(f'{c}: random sample (seed 0) of objects with bbox area >= 32x32, '
                     f'vertical-type {int((v[v.category_name == c]["shape"] == "vertical_type").sum())}, '
                     f'horizontal-type {int((v[v.category_name == c]["shape"] == "horizontal_type").sum())} in total',
                     fontsize=10, x=0.01, ha='left')
        fig.tight_layout(rect=(0.02, 0, 1, 0.93))
        fig.savefig(os.path.join(E, 'representative', f'{c.replace(" ", "_")}.png'), dpi=110, facecolor='white')
        plt.close(fig)
        del n_v, n_h

    print(json.dumps(summ, indent=1))
    print(g.to_string())
    print(fc.head(15).to_string(index=False))


if __name__ == '__main__':
    main()
