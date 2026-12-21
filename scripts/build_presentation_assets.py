"""Collect presentation material for RQ1-RQ4 into presentation_assets/ (copies only) and zip it.

Nothing under experiments/, docs/ or config/ is modified: files are copied (shutil.copy2), and the RQ1/RQ2 graphs
are re-drawn from the same CSV by scripts/summarize_q12.py into a temporary folder with a savefig wrapper
(300 dpi PNG + SVG); the CSV tables that script writes again are compared with the originals and must be identical.

Excluded on purpose: datasets (experiments/data), checkpoints (weights/), mass restored images
(experiments/eval/restored), per-run detections JSON, object-level raw tables, and the pre-direction-change
fine-tuning figures (experiments/eval/summary, experiments/eval/figures: made with the abandoned v1 model).

Rerun any time (it rebuilds the folder from scratch); RQ4 material is added automatically when it exists.
  python scripts/build_presentation_assets.py
"""
import csv
import datetime
import filecmp
import glob
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'presentation_assets')
ZIP = os.path.join(ROOT, 'presentation_assets.zip')
EV, R3, R4 = (os.path.join(ROOT, 'experiments', d) for d in ('eval', 'rq3', 'rq4'))
MANIFEST = []


def cp(src, dst_rel):
    src = os.path.join(ROOT, src) if not os.path.isabs(src) else src
    if not os.path.exists(src):
        return False
    dst = os.path.join(OUT, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    MANIFEST.append((dst_rel, os.path.relpath(src, ROOT), 'copy'))
    return True


def cp_glob(pattern, dst_dir, exclude=()):
    n = 0
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        if os.path.isfile(f) and not any(x in os.path.basename(f) for x in exclude):
            n += cp(f, os.path.join(dst_dir, os.path.basename(f)))
    return n


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def regen_q12_graphs():
    """Re-draw the RQ1/RQ2 graphs at 300 dpi + SVG into presentation_assets (original files untouched)."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    orig = Figure.savefig

    def savefig(self, fname, *a, **k):
        fname = str(fname)
        if fname.endswith('.png'):
            k = dict(k, dpi=300)
            orig(self, fname, *a, **k)
            k.pop('dpi')
            orig(self, fname[:-4] + '.svg', *a, **k)
        else:
            orig(self, fname, *a, **k)

    tmp = tempfile.mkdtemp(prefix='q12_')
    Figure.savefig = savefig
    argv = sys.argv
    try:
        sys.argv = ['summarize_q12.py', '--out', tmp]
        cwd = os.getcwd()
        os.chdir(ROOT)
        runpy.run_path(os.path.join(ROOT, 'scripts', 'summarize_q12.py'), run_name='__main__')
        os.chdir(cwd)
    finally:
        sys.argv = argv
        Figure.savefig = orig
    same = {}
    for f in ('q1_table.csv', 'q2_table.csv', 'scatter_corr.csv'):
        same[f] = filecmp.cmp(os.path.join(tmp, f), os.path.join(EV, 'summary_q12', f), shallow=False)
    assert all(same.values()), f'regenerated tables differ from the originals: {same}'
    gdir = os.path.join(OUT, 'RQ1_RQ2', 'graphs')
    os.makedirs(gdir, exist_ok=True)
    for f in sorted(os.listdir(tmp)):
        if f.endswith(('.png', '.svg')):
            shutil.copy2(os.path.join(tmp, f), os.path.join(gdir, f))
            MANIFEST.append((os.path.join('RQ1_RQ2', 'graphs', f), 'scripts/summarize_q12.py (re-drawn, 300 dpi / SVG)',
                             'regenerated'))
    shutil.rmtree(tmp)
    return same


def env_md():
    import importlib
    import platform
    import torch
    lines = ['# 실행 환경과 모델 설정', '',
             f'(이 파일은 `scripts/build_presentation_assets.py`가 {datetime.date.today()}에 실제 환경에서 읽어 만들었다.)', '',
             '## 하드웨어·소프트웨어', '', '| 항목 | 값 |', '|---|---|',
             f'| GPU | {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"} |']
    try:
        drv = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version,memory.total', '--format=csv,noheader'],
                                      text=True).strip()
        lines.append(f'| GPU 드라이버, 메모리 | {drv} |')
    except Exception:
        pass
    lines += [f'| CPU 코어 | {os.cpu_count()} |', f'| OS | {platform.platform()} |',
              f'| Python | {sys.version.split()[0]} |',
              f'| PyTorch | {torch.__version__} (CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}) |']
    for name, mod in [('torchvision', 'torchvision'), ('ultralytics (YOLO)', 'ultralytics'), ('numpy', 'numpy'),
                      ('OpenCV', 'cv2'), ('scikit-image (SSIM)', 'skimage'), ('albumentations', 'albumentations'),
                      ('pandas', 'pandas'), ('scipy', 'scipy'), ('statsmodels', 'statsmodels'),
                      ('scikit-learn', 'sklearn'), ('matplotlib', 'matplotlib')]:
        try:
            lines.append(f'| {name} | {importlib.import_module(mod).__version__} |')
        except Exception:
            pass
    lines += ['', '## 모델', '', '| 모델 | 파일 | 크기 (bytes) | SHA-256 앞 16자 | 설정 |', '|---|---|--:|---|---|']
    for f, desc in [('weights/fpn_mobilenet.h5', 'DeblurGAN-v2 공개 가중치(FPN-MobileNetV2). 원본 predict.py와 같은 방식: '
                                                'train 모드(정규화 층이 이미지별 통계 사용), torch.no_grad, 배치 1'),
                    ('weights/fpn_inception.h5', 'DeblurGAN-v2 공개 가중치(FPN-Inception-ResNet-v2). 설정 동일'),
                    ('weights/yolo11n.pt', 'YOLO11n(COCO 사전학습). imgsz 640, conf 0.001, NMS IoU 0.7, max_det 300, '
                                           'fp32, 시드 0, cudnn deterministic')]:
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            lines.append(f'| {os.path.basename(f)} | `{f}` | {os.path.getsize(p)} | {sha(p)[:16]} | {desc} |')
    lines += ['', '모델 가중치 파일은 용량 때문에 이 폴더에 넣지 않았다(위 SHA-256으로 같은 파일인지 확인 가능).', '',
              '## 평가 설정(RQ1~RQ4 공통)', '',
              '- 평가 이미지: COCO val2017에서 시드 0으로 고른 1,000장(non-crowd 주석이 1개 이상), non-crowd GT 7,574개.',
              '- mAP: pycocotools COCOeval(bbox), YOLO conf 0.001의 전체 예측 사용.',
              '- Precision/Recall과 객체 단위 탐지 여부: 같은 클래스, IoU ≥ 0.5, score ≥ 0.25, COCOeval의 일대일 매칭, '
              'crowd는 무시 영역.',
              '- 화질: PSNR(이미지별 계산 후 평균), SSIM(skimage, 가우시안 창 σ=1.5), LPIPS(v0.1, AlexNet). '
              '모두 선명 원본 대비.',
              '- 모델 재학습 없음(모든 RQ는 공개 가중치로 추론만 함).', '',
              '## 설정 파일 사본', '',
              '- `rq3_config.json`: RQ3 실험 설정 전체(조건, 커널, 탐지 기준, 부트스트랩 등)',
              '- `deblurgan_config.yaml`: DeblurGAN-v2 저장소의 모델 설정(`config/config.yaml`)',
              '- `requirements-experiment.txt`: 실험용 패키지 목록']
    return '\n'.join(lines) + '\n'


def rq4_status():
    plan = os.path.join(R4, 'RQ4_EXPERIMENT_PLAN.md')
    res = os.path.join(R4, 'RQ4_RESULTS.md')
    done = os.path.exists(res) and os.path.exists(os.path.join(R4, 'STATUS_COMPLETE'))
    lines = ['# RQ4 진행 상태', '', f'(갱신: {datetime.datetime.now().isoformat(timespec="minutes")})', '']
    if done:
        lines += ['**완료.** 결과 문서는 `RQ4_RESULTS.md`, 수치는 `csv/`, 그래프는 `graphs/`, 사례 이미지는 `examples/`.']
    else:
        lines += ['**진행 중(미완료).** 아직 RQ4 결과는 없다. 이 폴더에는 실험 전에 고정한 계획서만 들어 있다.',
                  '실험이 끝나면 `scripts/build_presentation_assets.py`를 다시 실행해 결과 문서·CSV·그래프·사례를 추가한다.',
                  '', '- `RQ4_EXPERIMENT_PLAN.md`: 연구 질문, 가설 H1~H7, 주 검정 P1~P5, 판정 규칙(결과를 보기 전에 고정)',
                  '- `plan_lock.json`: 계획서를 고정한 시각과 SHA-256(이후 계획서가 바뀌지 않았음을 확인하는 용도)']
        if os.path.exists(os.path.join(R4, 'RQ4_RUN_NOTES.md')):
            lines.append('- `RQ4_RUN_NOTES.md`: 실행 중 기록(실측 시간, 재사용 검증 등)')
    return '\n'.join(lines) + '\n', done


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    # 00 overview, 01 environment
    cp('docs/explainer/project_summary.html', '00_project_overview/project_summary.html')
    for f in ('index.html', 'data.js'):
        cp(f'docs/explainer/{f}', f'00_project_overview/explainer/{f}')
    cp_glob('docs/explainer/img/*', '00_project_overview/explainer/img')
    os.makedirs(os.path.join(OUT, '01_environment'), exist_ok=True)
    open(os.path.join(OUT, '01_environment', 'environment.md'), 'w').write(env_md())
    MANIFEST.append(('01_environment/environment.md', '(generated from the live environment)', 'generated'))
    cp('experiments/rq3/config.json', '01_environment/rq3_config.json')
    cp('config/config.yaml', '01_environment/deblurgan_config.yaml')
    cp('requirements-experiment.txt', '01_environment/requirements-experiment.txt')

    # RQ1 / RQ2
    cp('RESULTS.md', 'RQ1_RQ2/RESULTS.md')
    cp('experiments/eval/summary_q12/observations.md', 'RQ1_RQ2/observations.md')
    cp('experiments/eval/summary_q12/tables.md', 'RQ1_RQ2/tables.md')
    cp('experiments/eval/results.csv', 'RQ1_RQ2/csv/results_all_runs.csv')
    for f in ('q1_table.csv', 'q2_table.csv', 'scatter_corr.csv'):
        cp(f'experiments/eval/summary_q12/{f}', f'RQ1_RQ2/csv/{f}')
    cp('experiments/q1_data/summary_5level.csv', 'RQ1_RQ2/csv/blur_levels_summary_5level.csv')
    cp('experiments/q1_data/classic_params.json', 'RQ1_RQ2/csv/classic_params.json')
    cp('experiments/q1_data/example_ids.json', 'RQ1_RQ2/csv/example_ids.json')
    same = regen_q12_graphs()
    for sub in ('success_failure', 'scene_blur', 'scene_noise'):
        cp_glob(f'experiments/eval/figures_q12/{sub}/*.png', f'RQ1_RQ2/examples/{sub}')

    # RQ3
    cp('experiments/rq3/RQ3_RESULTS.md', 'RQ3/RQ3_RESULTS.md')
    cp_glob('experiments/rq3/figures/*', 'RQ3/graphs')
    for f in ('fig_eda_class_ar.png', 'fig_eda_class_ar.svg'):
        cp(f'experiments/rq3/eda/{f}', f'RQ3/graphs/{f}')
    for f in ('kernels.png', 'kernels.svg', 'direction_demo.png'):
        cp(f'experiments/rq3/kernels/{f}', f'RQ3/graphs/{f}')
    cp_glob('experiments/rq3/examples/case_*', 'RQ3/examples')
    cp_glob('experiments/rq3/eda/representative/*.png', 'RQ3/eda_representative')
    cp_glob('experiments/rq3/metrics/*.csv', 'RQ3/csv/metrics')
    cp_glob('experiments/rq3/statistics/*.csv', 'RQ3/csv/statistics')
    for src, dst in [('predictions/results.csv', 'runs_results.csv'),
                     ('diagnostic_rot90/rot_diag_summary.csv', 'rot90_diagnostic_summary.csv'),
                     ('diagnostic_rot90/results.csv', 'rot90_diagnostic_runs.csv'),
                     ('eda/ar_group_summary.csv', 'eda_ar_group_summary.csv'),
                     ('eda/size_x_ar.csv', 'eda_size_x_ar.csv'), ('eda/class_x_ar.csv', 'eda_class_x_ar.csv'),
                     ('eda/flip_candidates.csv', 'eda_flip_candidates.csv'),
                     ('kernels/kernel_check.csv', 'kernel_check.csv'),
                     ('examples/cases.csv', 'example_cases.csv'), ('examples/case_counts.csv', 'example_case_counts.csv'),
                     ('examples/regeneration_check.csv', 'example_regeneration_check.csv'),
                     ('object_level/consistency_check.csv', 'object_level_consistency_check.csv'),
                     ('smoke/results.csv', 'smoke_results.csv'), ('analysis_times.csv', 'analysis_times.csv'),
                     ('regression_check.json', 'regression_check.json')]:
        cp(f'experiments/rq3/{src}', f'RQ3/csv/{dst}')

    # RQ4 (plan now; results when complete)
    txt, rq4_done = rq4_status()
    os.makedirs(os.path.join(OUT, 'RQ4'), exist_ok=True)
    open(os.path.join(OUT, 'RQ4', 'STATUS.md'), 'w').write(txt)
    MANIFEST.append(('RQ4/STATUS.md', '(generated)', 'generated'))
    cp('experiments/rq4/RQ4_EXPERIMENT_PLAN.md', 'RQ4/RQ4_EXPERIMENT_PLAN.md')
    cp('experiments/rq4/plan_lock.json', 'RQ4/plan_lock.json')
    cp('experiments/rq4/RQ4_RUN_NOTES.md', 'RQ4/RQ4_RUN_NOTES.md')
    if rq4_done:
        cp('experiments/rq4/RQ4_RESULTS.md', 'RQ4/RQ4_RESULTS.md')
        cp_glob('experiments/rq4/figures/*', 'RQ4/graphs')
        cp_glob('experiments/rq4/examples/*.png', 'RQ4/examples')
        cp_glob('experiments/rq4/examples/*.csv', 'RQ4/csv')
        for sub in ('metrics', 'statistics', 'latency', 'calibration'):
            cp_glob(f'experiments/rq4/{sub}/*.csv', f'RQ4/csv/{sub}')
            cp_glob(f'experiments/rq4/{sub}/*.json', f'RQ4/csv/{sub}')
        cp('experiments/rq4/predictions/results.csv', 'RQ4/csv/runs_results.csv')
        cp('experiments/rq4/holdout/predictions/results.csv', 'RQ4/csv/holdout_runs_results.csv')
        # verification records (AI-written code checks)
        cp_glob('experiments/rq4/smoke/*.csv', 'RQ4/csv/verification')
        cp_glob('experiments/rq4/smoke/*.json', 'RQ4/csv/verification')
        cp('experiments/rq4/object_level/consistency_check.csv', 'RQ4/csv/verification/object_level_consistency_check.csv')
        cp('experiments/rq4/predictions/reuse_map.csv', 'RQ4/csv/verification/reuse_map.csv')
        cp('experiments/rq4/data/id_check.json', 'RQ4/csv/verification/holdout_id_check.json')
        cp('experiments/rq4/RQ4_numbers.json', 'RQ4/csv/verification/RQ4_numbers.json')

    # README (descriptions) + MANIFEST
    import readme_presentation as rd  # text kept in a separate module (scripts/readme_presentation.py)
    open(os.path.join(OUT, 'README.md'), 'w').write(rd.readme(OUT, rq4_done, same))
    with open(os.path.join(OUT, 'MANIFEST.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['asset_path', 'source', 'kind', 'bytes', 'sha256', 'identical_to_source'])
        for rel, src, kind in sorted(MANIFEST):
            p = os.path.join(OUT, rel)
            ident = ''
            if kind == 'copy':
                ident = filecmp.cmp(p, os.path.join(ROOT, src), shallow=False)
                assert ident, rel
            wr.writerow([rel, src, kind, os.path.getsize(p), sha(p), ident])

    n = sum(len(fs) for _, _, fs in os.walk(OUT)) + 1
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
    json.dump(dict(built=datetime.datetime.now().isoformat(timespec='seconds'), n_files=n, bytes=size,
                   rq4_complete=rq4_done), open(os.path.join(OUT, 'build_info.json'), 'w'), indent=1)
    if os.path.exists(ZIP):
        os.remove(ZIP)
    with zipfile.ZipFile(ZIP, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for dp, _, fs in os.walk(OUT):
            for f in sorted(fs):
                p = os.path.join(dp, f)
                z.write(p, os.path.relpath(p, ROOT))
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        nz = len(z.namelist())
    print(f'{n} files, {size / 1e6:.1f} MB -> {OUT}; zip {os.path.getsize(ZIP) / 1e6:.1f} MB ({nz} entries) -> {ZIP}; '
          f'RQ4 complete: {rq4_done}; regenerated q12 tables identical: {same}')


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    main()
