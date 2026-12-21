# 모션 블러 복원이 객체 탐지에 미치는 영향

**DeblurGAN-v2로 사진을 선명하게 만들면 YOLO11n이 놓친 물체를 다시 찾을 수 있을까?**

COCO 이미지 1,000장에 모션 블러를 합성하고 같은 물체를 복원 전후에 추적했다. 복원 후 탐지 성능은 좋아졌지만, 블러 길이가 같아도 **번진 방향**에 따라 탐지율이 달랐다.

[블러와 노이즈 실험](RESULTS.md) · [객체 형태와 방향 분석](experiments/rq3/RQ3_RESULTS.md) · [회전 복원 실험](experiments/rq4/RQ4_RESULTS.md) · [원본 모델 사용법](README.upstream.md)

![21 px 수직 블러를 적용한 코끼리 두 사례. 첫 장은 회전 TTA에서만, 둘째 장은 표준 복원과 회전 순차 복원에서 탐지됐다.](docs/slides/detection-examples.png)

두 사진 모두 수직으로 21 px만큼 흐려졌다. 위쪽 코끼리는 두 방향의 복원 결과를 평균했을 때만 잡혔다. 아래쪽 코끼리는 오히려 평균을 내면 놓쳤다. 그래서 평균 재현율과 함께 **블러 방향별로 어떤 물체를 찾고 놓쳤는지**도 살펴봤다.

## 주요 결과

| 연구 질문 | 관찰한 결과 |
| --- | --- |
| **RQ1** · 블러로 잃은 탐지 성능을 얼마나 되찾을까? | 직선 블러 24 dB에서 mAP50–95가 원본 0.3933에서 0.2293으로 떨어졌다. Inception으로 복원하면 0.3546까지 올라 **손실의 76.4%**를 회복했다. |
| **RQ2** · 노이즈가 섞이면 어떤 전처리가 도움이 될까? | 같은 블러에 소금·후추 잡음 3%를 더했을 때 Inception 단독 mAP는 0.0642였다. 3×3 중앙값 필터를 먼저 적용하면 **0.3420**으로 올랐다. |
| **RQ3** · 물체의 형태와 블러 방향은 어떤 관계가 있을까? | 21 px 블러에서 가로로 긴 물체는 수직 블러에 더 취약했다. 전체 물체의 수평·수직 탐지율 격차는 복원 전 **0.4%p**에서 MobileNet 복원 후 **8.8%p**로 커졌다. |
| **RQ4** · 입력을 돌려 복원하면 격차를 줄일 수 있을까? | MobileNet에서 회전 TTA는 격차를 **1.3%p**로 줄였다. 회전 순차 복원이 단순 반복 복원보다 평균 탐지율을 높인다는 근거는 부족했다. |

### 블러 강도와 노이즈에 따른 탐지 성능

직선 블러와 궤적 블러에서 복원 방법별 mAP50–95를 비교했다. 가로축은 블러 강도를 맞추는 데 사용한 목표 PSNR이다. 값이 작을수록 블러가 강하다.

![직선 블러와 궤적 블러의 다섯 강도에서 복원 방법별 YOLO11n mAP50–95 비교](experiments/eval/summary_q12/q1_map.png)

![소금·후추 잡음과 가우시안 잡음의 강도에 따른 전처리 및 복원 방법별 mAP50–95 비교](experiments/eval/summary_q12/q2_map.png)

[손실된 mAP 회복률](experiments/eval/summary_q12/q1_gap.png) · [화질 지표와 탐지 성능의 관계](experiments/eval/summary_q12/scatter_restoration_vs_map.png)

<details>
<summary><strong>발표 슬라이드 보기</strong> · 블러 강도, 노이즈 전처리, 방향 편향</summary>

![직선 및 궤적 블러 강도에 따른 탐지 성능과 24 dB 조건의 복원 방법별 mAP](docs/slides/blur-severity.png)

![소금·후추 잡음 3%를 더한 조건에서 중앙값 필터를 적용한 결과](docs/slides/noise.png)

![표준 복원과 90도 회전 복원에서 수평과 수직 탐지율 차이의 부호가 바뀌는 현상](docs/slides/directional-bias.png)

</details>

## 실험 설계

평가 이미지마다 블러 조건과 복원 방법만 바꿨다. DeblurGAN-v2의 두 생성자와 YOLO11n은 모두 공개 사전학습 가중치를 고정해 사용했다.

[![COCO 데이터 분할, 네 가지 실험 조건, 공통 평가 지표와 복원 성공 및 실패 사례](docs/figures/research-architecture.png)](docs/figures/research-architecture.png)

<details>
<summary><strong>데이터 분할과 평가 기준 보기</strong></summary>

- **데이터** · COCO val2017에서 평가용 1,000장, 블러 강도 보정용 200장, 독립 검증용 791장을 서로 겹치지 않게 구성했다.
- **복원** · FPN-MobileNetV2와 FPN-Inception-ResNet-v2를 비교했다. RQ1의 Wiener와 Richardson–Lucy 필터에는 합성에 쓴 블러 커널을 제공했다.
- **탐지** · YOLO11n의 입력 크기를 640으로 설정했다. mAP50–95는 신뢰도 0.001 이상인 예측을 COCOeval로 평가했다. 재현율은 군중 주석을 제외한 정답 7,574개 중 클래스가 같고 IoU ≥ 0.5, 신뢰도 ≥ 0.25인 예측과 일대일로 매칭된 비율이다.
- **화질** · 선명한 원본을 기준으로 PSNR, SSIM, LPIPS를 계산했다. 화질과 탐지 성능이 함께 개선되는지도 확인했다.
- **방향** · 0°, 45°, 90°, 135°에 11, 21, 31 px 블러를 적용했다. 물체 형태는 정답 상자의 가로세로 비율로 분류했다.

</details>

### 객체 형태와 블러 방향

가로로 긴 물체와 세로로 긴 물체를 나눠 보면, 21 px 블러에서 수평·수직 재현율 차이는 각각 +3.5%p와 −1.3%p였다. 아래 그림은 같은 물체를 복원 전후에 비교한 결과다.

![21 px 블러에서 정답 박스의 종횡비와 블러 방향에 따른 복원 전후 재현율 비교](experiments/rq3/figures/fig2_heatmap_L21.png)

## 회전 TTA와 순차 복원

블러 이미지를 90° 돌려 복원한 뒤 원래 방향으로 되돌리자, MobileNet의 수평·수직 재현율 차이가 **+8.8%p에서 −8.0%p**로 뒤집혔다. 이를 바탕으로 두 가지 복원 방법을 비교했다.

- **회전 TTA(C)**는 같은 입력을 원래 방향과 90° 회전한 방향에서 각각 복원한다. 두 결과의 방향을 맞춘 뒤 픽셀별로 평균한다.
- **회전 순차 복원(E)**은 첫 복원 결과를 90° 돌려 한 번 더 복원한다. 회전 없이 두 번 복원한 D와 순서를 바꾼 F를 대조군으로 뒀다.

[![표준 복원 A, 회전 복원 B, 병렬 평균 C, 단순 반복 D, 회전 순차 E, 역순 F의 처리 과정과 공통 평가 절차](docs/figures/inference-strategies.png)](docs/figures/inference-strategies.png)

### 방향 격차와 평균 재현율

MobileNet으로 21 px 직선 블러를 복원한 결과다. 평균은 네 방향의 재현율을 동일한 비중으로 계산했고, 격차는 수평과 수직 재현율 차이의 절댓값이다.

| 방법 | 평균 재현율 | 가장 낮은 방향의 재현율 | 방향 격차 | 장당 복원 시간 |
| --- | ---: | ---: | ---: | ---: |
| A · 표준 복원 | 30.39% | 24.0% | 8.8%p | **19.8 ms** |
| C · 회전 TTA | 30.64% | **28.1%** | **1.3%p** | 37.8 ms |
| D · 단순 반복 | **30.76%** | 24.5% | 8.7%p | 31.0 ms |
| E · 회전 순차 | 30.74% | 24.9% | 8.0%p | 34.9 ms |

![MobileNet과 Inception에서 21 px 블러의 네 방향별 재현율과 복원 방법 비교](experiments/rq4/figures/fig2_direction_recall_L21.png)

[수평·수직 재현율 격차](experiments/rq4/figures/fig3_abs_gap_L21.png) · [평균 재현율과 방향 격차](experiments/rq4/figures/fig4_mean_vs_gap_L21.png) · [탐지 성능과 추론 시간](experiments/rq4/figures/fig10_accuracy_vs_cost.png)

회전 TTA는 수직 블러에서 재현율을 높인 대신 수평 블러에서 일부 성능을 잃었다. 평균 재현율의 변화는 **+0.25%p**였고, 복원 시간은 약 1.9배로 늘었다. 시간은 RTX 4090에서 배치 크기 1로 측정했으며 YOLO 추론 시간은 제외했다.

**두 번째 복원에서 회전이 도움이 되는지** 알아보기 위해 E와 D를 비교했다. 평균 재현율 차이는 −0.02%p였고 95% 신뢰구간은 −0.18~+0.14%p로 0을 포함했다.

<details>
<summary><strong>발표 슬라이드 보기</strong> · 두 백본의 회전 TTA 결과와 독립 검증</summary>

![회전 TTA 적용 후 방향 격차가 MobileNet에서 8.8에서 1.3%p로, Inception에서 3.9에서 0.6%p로 감소](docs/slides/rotation-tta.png)

![별도 791장에서 MobileNet은 방향 격차 감소를 재확인했으며 Inception은 통계적으로 불확실했다.](docs/slides/holdout.png)

</details>

### 검증 범위

RQ3 결과를 바탕으로 RQ4를 설계해, 별도로 남겨 둔 **791장**에서 주요 검정을 반복했다. MobileNet은 회전 TTA로 방향 격차가 8.4%p에서 0.4%p로 줄었다(Holm 보정 p = 0.008). Inception은 2.5%p에서 1.1%p로 줄었지만 통계적으로 유의하지 않았다(Holm 보정 p = 0.736).

이 결과는 COCO 이미지에 합성한 모션 블러와 YOLO11n에 한정된다. 실제 카메라 흔들림이나 다른 탐지기에서도 같은 현상이 나타나는지는 추가 검증이 필요하다.

## DeblurGAN-v2 원 논문의 성능 비교

아래는 [Kupyn 외, ICCV 2019](https://arxiv.org/abs/1908.03826)의 [원본 저장소 자료](README.upstream.md)다. 위에서 측정한 COCO 객체 탐지 결과와 구분해, 복원 모델 자체의 화질과 연산량을 비교할 수 있도록 정리했다.

### 복원 화질과 연산량

가로축은 연산량(FLOPs), 세로축은 원본과 복원 이미지의 구조적 유사도(SSIM)다. 왼쪽에 있을수록 연산량이 적고 위에 있을수록 구조적 유사도가 높다.

![DeblurGAN-v2의 세 백본과 DeblurGAN, SRN, DeepDeblur의 SSIM 및 연산량 비교](doc_images/ssim_flops_plot.png)

### 데이터셋별 성능 비교표

**GoPro**

![GoPro 데이터셋에서 복원 모델별 성능 비교](doc_images/gopro_table.png)

**Lai**

![Lai 데이터셋에서 복원 모델별 성능 비교](doc_images/lai_table.png)

[DVD 비교표](doc_images/dvd_table.png) · [Köhler 비교표](doc_images/kohler_table.png)

### 모델별 복원 결과

**Köhler 데이터셋**

![Köhler 데이터셋의 동일 장면에 여러 복원 모델을 적용한 결과](doc_images/kohler_visual.png)

**Restore 데이터셋**

![Restore 데이터셋에서 다양한 복원 모델의 출력 비교](doc_images/restore_visual.png)

### 원본 모델 구조와 학습 기록

![DeblurGAN-v2 원 논문의 모델 구조](doc_images/pipeline.jpg)

![원본 저장소에 공개된 TensorBoard 학습 기록](doc_images/tensorboard2.png)

## 코드와 실험 기록

| 실험 | 실행 코드 | 결과 보고서 |
| --- | --- | --- |
| 블러 강도와 노이즈 | [RQ1](scripts/run_q1.sh) · [RQ2](scripts/run_q2.sh) | [방법별 mAP와 화질](RESULTS.md) |
| 객체 형태와 방향 | [추론](scripts/run_rq3.py) · [분석](scripts/run_rq3_analysis.sh) | [객체 단위 분석](experiments/rq3/RQ3_RESULTS.md) |
| 회전 기반 복원 | [추론](scripts/run_rq4.py) · [분석](scripts/run_rq4_analysis.sh) | [대조군, 통계 검정과 추론 비용](experiments/rq4/RQ4_RESULTS.md) |

[실험 의존성](requirements-experiment.txt) · [변경 기록](CHANGES.md)

이 프로젝트는 Kupyn 외의 [DeblurGAN-v2 (ICCV 2019)](https://arxiv.org/abs/1908.03826)를 사용했다. 원 저자의 모델 설명, 사전학습 가중치, 학습·추론 명령과 인용 정보는 [원본 문서](README.upstream.md)에 보존했다.
