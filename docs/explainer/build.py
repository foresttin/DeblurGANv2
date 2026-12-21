"""Build the data and example crops for the plain-language explainer page (docs/explainer/index.html).

Every number on the page comes from data.js, which this script writes from the evaluation CSVs:
  experiments/eval/results.csv, experiments/eval/summary_q12/{q1_table,q2_table,scatter_corr}.csv,
  experiments/eval/per_image/<tag>__<cond>.csv (matched detections of the example image)
Example crops: one of the 10 fixed example images, a 256 px square around its largest object, as JPEG in img/.
Also writes project_summary.html: index.html with data.js and every crop inlined, so the page opens and travels as one
file (fonts still come from Google Fonts when online; offline it falls back to system fonts).
Numbers written in the page's prose were copied from RESULTS.md and checked against it by hand.
Usage (from the repo root): python docs/explainer/build.py  (after editing index.html, run it again)
"""
import base64
import csv
import json
import os

import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(ROOT, 'experiments/eval')
DATA = os.path.join(ROOT, 'experiments/data/eval1000')
ANN = os.path.join(ROOT, 'experiments/data/annotations/instances_eval1000.json')
SCENE = 158956  # one of experiments/q1_data/example_ids.json
CROP = 256
LEVELS = [28, 26, 24, 22, 20]
BLURS = ['linear', 'traj']
Q1 = ['none', 'v2_mobilenet', 'v2_inception', 'wiener_known', 'rl_known']
Q2 = ['none', 'v2_mobilenet', 'median3_v2_mobilenet', 'v2_inception', 'median3_v2_inception']
NOISES = ['0', 'sp1', 'sp3', 'sp5', 'g5', 'g10', 'g15']
KEYS = ['psnr', 'ssim', 'lpips', 'map50_95', 'map50', 'gap_closed', 'deblur_e2e_ms_mean']


def num(x):
    return None if x in (None, '') else round(float(x), 4)


def rows(path):
    return list(csv.DictReader(open(path)))


def main():
    res = {(r['model_tag'], r['condition']): r for r in rows(os.path.join(EVAL, 'results.csv'))}
    sharp = res[('none', 'sharp')]
    d = {'sharp': {'map50_95': num(sharp['map50_95']), 'map50': num(sharp['map50'])}, 'q1': {}, 'q2': {},
         'kernel': {}, 'scene': SCENE}

    for r in rows(os.path.join(EVAL, 'summary_q12/q1_table.csv')):
        d['q1'].setdefault(r['blur'], {}).setdefault(r['target_db'], {})[r['method']] = {k: num(r.get(k)) for k in KEYS}
        d['kernel'].setdefault(r['blur'], {})[r['target_db']] = {
            'param': r['kernel_param'], 'blurred_psnr': num(r['blurred_psnr']),
            'extent_mean': num(r['kernel_extent_mean_px']), 'extent_max': num(r['kernel_extent_max_px'])}
    for r in rows(os.path.join(EVAL, 'summary_q12/q2_table.csv')):
        kind = 'sp' if r['noise'].startswith('Salt') else 'g'
        key = '0' if r['noise_level'] == '0' else f"{kind}{r['noise_level']}"
        d['q2'].setdefault(r['blur'], {}).setdefault(key, {})[r['method']] = {k: num(r.get(k)) for k in KEYS}

    # scatter: the same points as summarize_q12.py (questions 1 and 2, sharp row excluded)
    pts = []
    for (tag, cond), r in res.items():
        if tag in set(Q1 + Q2) and cond.split('+')[0] in {f'{b}_{t}db' for b in BLURS for t in LEVELS} \
                and r.get('psnr') not in (None, ''):
            pts.append({'tag': tag, 'cond': cond, 'q': 2 if '+' in cond else 1,
                        'psnr': num(r['psnr']), 'map': num(r['map50_95'])})
    d['scatter'] = pts
    d['corr'] = {r['metric']: {k: num(r[k]) if k != 'metric' else r[k] for k in r}
                 for r in rows(os.path.join(EVAL, 'summary_q12/scatter_corr.csv'))}

    # example crops and matched detections of the example image
    ann = json.load(open(ANN))
    fname = next(im['file_name'] for im in ann['images'] if im['id'] == SCENE).rsplit('.', 1)[0] + '.png'
    big = max((a for a in ann['annotations'] if a['image_id'] == SCENE and not a['iscrowd']), key=lambda a: a['area'])
    ref = cv2.imread(os.path.join(DATA, 'sharp', fname))
    h, w = ref.shape[:2]
    s = min(CROP, h, w)
    cx, cy = big['bbox'][0] + big['bbox'][2] / 2, big['bbox'][1] + big['bbox'][3] / 2
    x0, y0 = int(min(max(cx - s / 2, 0), w - s)), int(min(max(cy - s / 2, 0), h - s))
    os.makedirs(os.path.join(OUT, 'img'), exist_ok=True)
    tp = {}

    def save(tag, cond, name):
        if tag == 'sharp':
            p = os.path.join(DATA, 'sharp', fname)
        elif tag == 'none' and '+' not in cond:
            p = os.path.join(DATA, cond, fname)
        else:
            p = os.path.join(EVAL, 'restored', tag, cond, fname)
        im = cv2.imread(p)
        assert im is not None, p
        cv2.imwrite(os.path.join(OUT, 'img', name), im[y0:y0 + s, x0:x0 + s], [cv2.IMWRITE_JPEG_QUALITY, 85])
        pi = os.path.join(EVAL, 'per_image', f"{'none' if tag == 'sharp' else tag}__{'sharp' if tag == 'sharp' else cond}.csv")
        r = next(x for x in csv.DictReader(open(pi)) if int(x['image_id']) == SCENE)
        tp[name] = [int(r['tp_c25']), int(r['n_gt'])]

    save('sharp', '', 'sharp.jpg')
    for b in BLURS:
        for t in LEVELS:
            for tag in Q1:
                save(tag, f'{b}_{t}db', f'q1_{b}_{t}_{tag}.jpg')
        for n in NOISES:
            cond = f'{b}_24db' if n == '0' else f'{b}_24db+{n}'
            for tag in Q2:
                save(tag, cond, f'q2_{b}_{n}_{tag}.jpg')
    d['tp'] = tp

    data_js = ('// generated by docs/explainer/build.py from experiments/eval/*.csv; do not edit by hand\n'
               'window.DATA = ' + json.dumps(d, ensure_ascii=False, separators=(',', ':')) + ';\n')
    with open(os.path.join(OUT, 'data.js'), 'w') as f:
        f.write(data_js)

    html = open(os.path.join(OUT, 'index.html')).read()
    tag = '<script src="data.js"></script>'
    assert html.count(tag) == 1
    imgs = {n: 'data:image/jpeg;base64,' + base64.b64encode(open(os.path.join(OUT, 'img', n), 'rb').read()).decode()
            for n in sorted(tp)}
    inline = '<script>\n' + data_js + 'window.IMG = ' + json.dumps(imgs, separators=(',', ':')) + ';\n</script>'
    with open(os.path.join(OUT, 'project_summary.html'), 'w') as f:
        f.write(html.replace(tag, inline))
    print(f"data.js and project_summary.html written, {len(tp)} crops, {len(pts)} scatter points")


if __name__ == '__main__':
    main()
