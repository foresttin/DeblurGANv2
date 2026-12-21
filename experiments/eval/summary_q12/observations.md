아래 숫자는 모두 `scripts/write_observations_q12.py`가 `experiments/eval/results.csv`에서 계산해 넣은 값이다. 해석 없이 표에서 읽히는 사실만 적었다. "메운 비율" = (방법 mAP − 복원 없음 mAP) / (선명 원본 mAP − 복원 없음 mAP).

### 질문 1

- 복원 없음 mAP50-95 (선형, 28→20 dB): 0.3592 → 0.3181 → 0.2293 → 0.1053 → 0.0289. 선명 원본은 0.3933.
- 복원 없음 mAP50-95 (궤적, 28→20 dB): 0.3735 → 0.3523 → 0.3070 → 0.2090 → 0.0958. 선명 원본은 0.3933.
- mAP50-95가 가장 높은 복원 방법 (선형): 28 dB RL (커널 앎) (0.3854), 26 dB RL (커널 앎) (0.3732), 24 dB v2-Inception (0.3546), 22 dB v2-Inception (0.3063), 20 dB v2-Inception (0.1986).
- mAP50-95가 가장 높은 복원 방법 (궤적): 28 dB RL (커널 앎) (0.3916), 26 dB RL (커널 앎) (0.3860), 24 dB Wiener (커널 앎) (0.3750), 22 dB Wiener (커널 앎) (0.3525), 20 dB Wiener (커널 앎) (0.2959).
- v2-Inception의 mAP50-95가 v2-MobileNet보다 높은 조건: 8/10개. 낮거나 같은 조건: 선형 28dB (0.3781 vs 0.3790), 궤적 28dB (0.3796 vs 0.3830).
- 선형: 커널을 아는 방법(Wiener 또는 RL 중 높은 쪽)의 mAP50-95가 DeblurGAN-v2 두 모델 중 높은 쪽 이상인 조건 2/5개 (28 dB, 26 dB).
- 궤적: 커널을 아는 방법(Wiener 또는 RL 중 높은 쪽)의 mAP50-95가 DeblurGAN-v2 두 모델 중 높은 쪽 이상인 조건 5/5개 (28 dB, 26 dB, 24 dB, 22 dB, 20 dB).
- 선형 20dB 메운 비율: v2-MobileNet 20.6%, v2-Inception 46.6%, Wiener (커널 앎) 32.8%, RL (커널 앎) 26.4%.
- 궤적 20dB (극한) 메운 비율: v2-MobileNet 8.8%, v2-Inception 12.6%, Wiener (커널 앎) 67.3%, RL (커널 앎) 55.7%.
- 복원 방법 4개 중 PSNR 최고 방법과 mAP50-95 최고 방법이 같은 조건: 8/10개. 다른 조건: 선형 24dB (PSNR 최고 RL (커널 앎) 27.73 dB, mAP 최고 v2-Inception 0.3546); 궤적 24dB (PSNR 최고 RL (커널 앎) 31.11 dB, mAP 최고 Wiener (커널 앎) 0.3750).
- 궤적 블러 5단계에서 커널을 아는 두 방법 중 낮은 쪽 PSNR과 DeblurGAN-v2 두 모델 중 높은 쪽 PSNR의 차이: +4.10~+7.66 dB.

### 질문 2 (블러 24 dB + 노이즈)

- 선형 24 dB, 노이즈 없음 mAP50-95: 처리 없음 0.2293, v2-MobileNet 0.3417, median→v2-MobileNet 0.3386, v2-Inception 0.3546, median→v2-Inception 0.3483.
- 궤적 24 dB, 노이즈 없음 mAP50-95: 처리 없음 0.3070, v2-MobileNet 0.3475, median→v2-MobileNet 0.3404, v2-Inception 0.3561, median→v2-Inception 0.3475.
- salt & pepper 1/3/5%, 블러 2종(6개 조건) 메운 비율: v2-MobileNet 단독 0.4%~5.1%, v2-Inception 단독 1.5%~13.7%, median→v2-MobileNet 79.4%~82.5%, median→v2-Inception 82.4%~85.0%.
- median→v2-MobileNet mAP50-95 (선형, S&P 0→1→3→5%): 0.3386 → 0.3365 → 0.3322 → 0.3283.
- median→v2-Inception mAP50-95 (선형, S&P 0→1→3→5%): 0.3483 → 0.3472 → 0.3420 → 0.3378.
- median→v2-MobileNet mAP50-95 (궤적, S&P 0→1→3→5%): 0.3404 → 0.3402 → 0.3391 → 0.3357.
- median→v2-Inception mAP50-95 (궤적, S&P 0→1→3→5%): 0.3475 → 0.3479 → 0.3469 → 0.3439.
- S&P 6개 조건에서 v2 단독(두 모델)의 PSNR − 입력 PSNR: +0.01~+0.28 dB, LPIPS 0.5899~0.9009. median 적용 후 v2(두 모델)의 PSNR: 24.87~25.83 dB.
- 노이즈 없음(블러 2종)에서 median 적용 − 미적용 mAP50-95 차이: -0.0086~-0.0031.
- Gaussian 노이즈에서 mAP50-95가 가장 높은 방법 (선형): σ=5 median→v2-Inception (0.3202), σ=10 median→v2-Inception (0.2813), σ=15 median→v2-Inception (0.2375).
- Gaussian 노이즈에서 mAP50-95가 가장 높은 방법 (궤적): σ=5 v2-Inception (0.3301), σ=10 median→v2-Inception (0.2927), σ=15 median→v2-Inception (0.2485).
- Gaussian σ 0→5→10→15 mAP50-95 (선형): 처리 없음 0.2293 → 0.2196 → 0.1847 → 0.1486; v2-MobileNet 0.3417 → 0.2846 → 0.2143 → 0.1618; median→v2-MobileNet 0.3386 → 0.3105 → 0.2577 → 0.2038; v2-Inception 0.3546 → 0.3200 → 0.2592 → 0.1986; median→v2-Inception 0.3483 → 0.3202 → 0.2813 → 0.2375.
- Gaussian σ 0→5→10→15 mAP50-95 (궤적): 처리 없음 0.3070 → 0.2853 → 0.2322 → 0.1868; v2-MobileNet 0.3475 → 0.3040 → 0.2366 → 0.1833; median→v2-MobileNet 0.3404 → 0.3175 → 0.2673 → 0.2163; v2-Inception 0.3561 → 0.3301 → 0.2693 → 0.2080; median→v2-Inception 0.3475 → 0.3292 → 0.2927 → 0.2485.
- 노이즈 12개 조건 × 처리 4개 중 mAP50-95가 처리 없음보다 낮은 경우: 1개 (궤적 24dB + Gaussian σ=15 v2-MobileNet 0.1833 vs 처리 없음 0.1868).
- 노이즈 12개 조건에서 처리 방법 4개 중 PSNR 최고 방법과 mAP50-95 최고 방법이 같은 조건: 9/12개. 다른 조건: 궤적 24dB + S&P 1% (PSNR 최고 median→v2-MobileNet 25.02 dB, mAP 최고 median→v2-Inception 0.3479); 궤적 24dB + S&P 3% (PSNR 최고 median→v2-MobileNet 24.95 dB, mAP 최고 median→v2-Inception 0.3469); 궤적 24dB + Gaussian σ=5 (PSNR 최고 median→v2-MobileNet 24.69 dB, mAP 최고 v2-Inception 0.3301).
- 이미지 한 장 처리 시간(end-to-end 평균, ms, 질문 2 조건 범위): v2-MobileNet 14.05~15.00, median→v2-MobileNet 14.83~15.66, v2-Inception 35.68~37.33, median→v2-Inception 35.88~37.83.

### 복원 지표와 mAP50-95

- 질문 1·2의 (방법, 조건) 114개 점에서 mAP50-95와의 Spearman ρ: PSNR 0.9693, SSIM 0.9069, LPIPS -0.9521; Pearson r: PSNR 0.8731, SSIM 0.8544, LPIPS -0.9324.

- mAP50-95 차이의 통계적 불확실성(부트스트랩 신뢰구간 등)은 계산하지 않았다.
