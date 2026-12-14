"""Write RESULTS.md (step 6). Every number in it is read from a CSV, never typed by hand.

Sources:
  experiments/eval/results.csv                 all evaluation rows (step 4 script)
  experiments/eval/summary/question_{B,C}.csv  derived by scripts/summarize_results.py
  experiments/train/<run>/train_epoch_log.csv  per-epoch training log (train.py)
  experiments/eval/summary/observations.md     hand-written list of observed facts (inserted as is)

Rows whose model_tag ends in _v1bn8 (the invalid first fine-tuning, see CHANGES.md step 5-2) are left out.

Usage: python scripts/make_results_md.py [--out RESULTS.md]
"""
import argparse
import csv
import os

MODELS = [('none', '복원 없음'), ('pretrained_mobilenet', 'pretrained'), ('ft_adv0', 'ft λ=0'),
          ('ft_adv0.01', 'ft λ=0.01'), ('ft_adv0.1', 'ft λ=0.1')]
CONDS = ['sharp', 'linear_mid', 'linear_strong', 'traj_mid', 'traj_strong']
RUNS = ['ft_adv0', 'ft_adv0.01', 'ft_adv0.1']


def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def fmt(x, nd):
    return '' if x in (None, '') else f'{float(x):.{nd}f}'


def table(headers, body):
    out = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join('---' if i < 2 else '--:' for i in range(len(headers))) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in body]
    return '\n'.join(out)


def gap_closed(R, tag, cond):
    try:
        m, n, s = (float(R[(t, c)]['map50_95']) for t, c in ((tag, cond), ('none', cond), ('none', 'sharp')))
    except KeyError:
        return ''
    return f'{100 * (m - n) / (s - n):.1f}%'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='experiments')
    ap.add_argument('--out', default='RESULTS.md')
    a = ap.parse_args()
    ev = os.path.join(a.root, 'eval')
    R = {(r['model_tag'], r['condition']): r for r in rows(os.path.join(ev, 'results.csv'))
         if not r['model_tag'].endswith('_v1bn8')}
    present = [(c, t, lbl) for c in CONDS for t, lbl in MODELS if (t, c) in R]

    md = ['# 결과 요약',
          '',
          '이 문서의 표는 `scripts/make_results_md.py`가 아래 CSV에서 숫자를 그대로 읽어 만든 것이다. '
          '"관찰한 사실" 절만 손으로 썼다.',
          '',
          '- 평가 결과: `experiments/eval/results.csv`',
          '- 질문 B / C 표: `experiments/eval/summary/question_B.csv`, `question_C.csv` '
          '(`scripts/summarize_results.py`)',
          '- 학습 기록: `experiments/train/ft_adv*/train_epoch_log.csv`',
          '',
          '## 0. 조건',
          '',
          '- 평가 이미지: COCO val2017에서 시드를 고정해 고른 1000장. 블러 조건 4개(선형 중·강, 궤적 중·강)와 선명 원본.',
          '  - 선형: 길이 L=11(중), L=21(강) 픽셀, 방향 무작위.',
          '  - 궤적: Boracchi & Foi 방식. 블러 이미지의 평균 PSNR이 같은 강도의 선형 블러와 맞도록 커널 크기를 보정했다'
          '(3단계).',
          '- 복원 모델(모두 DeblurGAN-v2 MobileNet, `fpn_mobilenet`)',
          '  - `pretrained`: 공개 가중치 `fpn_mobilenet.h5`',
          '  - `ft λ=…`: `pretrained`에서 시작해 COCO val2017의 다른 3000장(평가 1000장과 겹치지 않음, '
          '선형 블러 L=5–25 px)으로 25 epoch fine-tuning. '
          'adversarial loss 가중치 λ만 다르고 나머지 설정은 같다. 평가는 마지막 epoch 체크포인트(`last_*.h5`)로 했다.',
          '- 탐지기: YOLO11n (COCO 사전학습), imgsz 640, conf 0.001, 이미지 한 장씩.',
          '- 복원은 원본 `predict.py`와 같은 방식(생성기 train 모드, 이미지 한 장씩)으로 했다.',
          '- 첫 번째 fine-tuning 결과(`*_v1bn8`)는 BatchNorm 통계 불일치 때문에 무효로 처리했고 이 문서에 넣지 않았다'
          '(CHANGES.md 5-2단계). 그 행은 `results.csv`에 태그 `*_v1bn8`로 남아 있다.',
          '']

    # 1. full results
    md += ['## 1. 전체 평가 결과', '',
           '### 1-1. 복원 화질과 속도', '',
           'PSNR·SSIM은 높을수록, LPIPS는 낮을수록 선명 원본에 가깝다. '
           '시간은 이미지 한 장당 평균 ms(`deblur_fwd_ms_mean`: 모델 forward만, `deblur_e2e_ms_mean`: 전처리~후처리 포함).',
           '']
    body = [[c, lbl, fmt(R[(t, c)]['psnr'], 2), fmt(R[(t, c)]['ssim'], 4), fmt(R[(t, c)]['lpips'], 4),
             fmt(R[(t, c)]['deblur_fwd_ms_mean'], 2), fmt(R[(t, c)]['deblur_e2e_ms_mean'], 2)]
            for c, t, lbl in present if c != 'sharp']
    md += [table(['조건', '모델', 'PSNR (dB)', 'SSIM', 'LPIPS', 'forward ms', 'e2e ms'], body), '']

    md += ['### 1-2. 탐지 성능', '',
           'mAP는 pycocotools COCOeval. P/R은 IoU 0.5, score ≥ 0.25 기준 micro 평균. '
           '"메운 비율" = (mAP − 복원 없음 mAP) / (선명 원본 mAP − 복원 없음 mAP), 같은 조건.',
           '']
    body = [[c, lbl] + [fmt(R[(t, c)][k], 4) for k in ('map50_95', 'map50', 'map_small', 'map_medium', 'map_large',
                                                       'ar100', 'precision_c025', 'recall_c025')]
            + [gap_closed(R, t, c) if t != 'none' and c != 'sharp' else '']
            for c, t, lbl in present]
    md += [table(['조건', '모델', 'mAP50-95', 'mAP50', 'mAP S', 'mAP M', 'mAP L', 'AR100', 'P', 'R', '메운 비율'],
                 body), '']

    # 2. training
    md += ['## 2. Fine-tuning 학습 기록', '',
           '검증 지표는 fine-tuning 데이터에서 떼어 둔 306장(중앙 256×256 crop)의 값이다(평가 1000장과 겹치지 않음). '
           '시간은 epoch별 `train_s + val_s`의 합.',
           '']
    body = []
    for run in RUNS:
        E = rows(os.path.join(a.root, 'train', run, 'train_epoch_log.csv'))
        if not E:
            continue
        best = max(E, key=lambda e: float(e['val_psnr']))
        total = sum(float(e['train_s']) + float(e['val_s']) for e in E)
        body.append([run, str(len(E)), f'{total / 60:.1f}', fmt(E[0]['val_psnr'], 2), fmt(E[-1]['val_psnr'], 2),
                     best['epoch'], fmt(best['val_psnr'], 2), fmt(E[-1]['train_loss_content'], 4),
                     fmt(E[-1]['train_loss_adv_weighted'], 4), fmt(E[-1]['train_loss_D'], 4)])
    md += [table(['run', 'epoch 수', '시간(분)', 'val PSNR (epoch 0)', 'val PSNR (마지막)', 'val PSNR 최고 epoch',
                  'val PSNR 최고', 'train content loss (마지막)', 'train adv loss×λ (마지막)', 'train D loss (마지막)'],
                 body), '',
           '손실 곡선: `experiments/train/loss_curves_all.png`, run별 `experiments/train/ft_adv*/loss_curves.png`.', '']

    # 3. question B
    B = rows(os.path.join(ev, 'summary', 'question_B.csv'))
    md += ['## 3. 질문 B: adversarial loss 가중치에 따른 변화 (선형 블러)', '',
           '그래프: `experiments/eval/summary/question_B.png` (점선 = 같은 조건의 pretrained).', '',
           table(['조건', '모델', 'PSNR (dB)', 'SSIM', 'LPIPS', 'mAP50-95', 'mAP50', '메운 비율'],
                 [[r['condition'], r['model'], r['psnr'], r['ssim'], r['lpips'], r['map50_95'], r['map50'],
                   r['gap_closed_map']] for r in B]), '']

    # 4. question C
    C = rows(os.path.join(ev, 'summary', 'question_C.csv'))
    md += ['## 4. 질문 C: 선형 블러 fine-tuning 효과가 궤적 블러에서도 유지되는가', '',
           '비교 대상: pretrained vs ft λ=0.01. 향상 = ft − pretrained (같은 조건). '
           '유지 비율 = 궤적에서의 향상 / 선형에서의 향상 (같은 강도). '
           '그래프: `experiments/eval/summary/question_C.png`.', '',
           '### 4-1. mAP50-95', '',
           table(['강도', '블러', '학습에 사용', 'mAP 복원 없음', 'mAP pretrained', 'mAP ft', 'mAP 향상',
                  '유지 비율 (mAP)'],
                 [[r['level'], r['blur'], r['trained_on'], r['map_none'], r['map_pretrained'], r['map_ft'],
                   r['gain_map50_95'], r['retention_map']] for r in C]), '',
           '### 4-2. 메운 비율 기준', '',
           table(['강도', '블러', '메운 비율 pretrained', '메운 비율 ft', '향상 (%p)', '유지 비율 (메운 비율)'],
                 [[r['level'], r['blur'], r['gap_closed_pretrained'], r['gap_closed_ft'], r['gain_gap_closed'],
                   r['retention_gap_closed']] for r in C]), '',
           '### 4-3. 화질 지표의 향상', '',
           table(['강도', '블러', 'PSNR 향상 (dB)', 'LPIPS 변화', '유지 비율 (PSNR)'],
                 [[r['level'], r['blur'], r['gain_psnr'], r['gain_lpips'], r['retention_psnr']] for r in C]), '',
           '유지 비율 칸이 비어 있으면 분모(선형에서의 향상)가 0이거나 값이 없는 경우다. '
           '분모가 0에 가깝거나 음수이면 비율은 크기·부호가 크게 흔들리므로 향상 값과 함께 봐야 한다.', '']

    # 5. figures
    md += ['## 5. 그림', '',
           '- `experiments/eval/summary/question_B.png`, `question_C.png`',
           '- `experiments/eval/figures/restore_<조건>.png`: 같은 이미지 3장의 복원 결과(가장 큰 물체 주변 crop)',
           '- `experiments/eval/figures/detect_<조건>.png`: 같은 이미지의 YOLO 탐지 결과(score ≥ 0.25)',
           '- `experiments/step3_data/blur_examples.png`, `calibration_curve.png`: 블러 예시와 궤적 커널 크기 보정',
           '']

    # 6. observations
    obs = os.path.join(ev, 'summary', 'observations.md')
    md += ['## 6. 관찰한 사실', '']
    md += [open(obs).read().strip() if os.path.exists(obs) else '(작성 전)', '']

    open(a.out, 'w').write('\n'.join(md))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
