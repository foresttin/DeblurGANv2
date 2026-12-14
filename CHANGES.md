# CHANGES — experiment 브랜치 변경 기록

원본 저장소: https://github.com/VITA-Group/DeblurGANv2 (master, 커밋 `c16bd9f`)
작업 브랜치: `experiment`

이 문서는 원본 코드에서 무엇을 왜 바꿨는지 단계별로 기록한다.
작업은 AI 코딩 도우미(Claude Code)와 함께 진행했다. 각 항목에 "누가 무엇을 했는지"를 함께 적었다.

---

## 1단계: 환경 설정 (2026-12-14)

### 환경

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 (sm_89, 24 GB), 드라이버 595.80 (CUDA 13.2 지원) |
| OS | Ubuntu 24.04 |
| Python | 3.10.22 (uv로 설치, venv: `/root/envs/deblurgan`) |
| PyTorch | torch 2.14.1+cu132, torchvision 0.29.2+cu132 (cuDNN 9.24) |
| 주요 패키지 | numpy 2.2.6, albumentations 2.0.8, scikit-image 0.25.2, opencv-python-headless 5.1.0.95 |

- conda가 없고 Ubuntu 24.04 apt에는 Python 3.10이 없어서, `uv python install 3.10`으로 Python 3.10을 받아 venv를 만들었다.
- PyTorch는 `requirements.txt`의 `torch>=1.0.1` 대신, 드라이버가 지원하는 CUDA 13.2와 맞는 공식 `cu132` 빌드를 설치했다. 이보다 높은 `cu134` 빌드도 있었지만 드라이버 버전(13.2)을 넘어서 쓰지 않았다.
- 나머지 패키지는 `requirements.txt`의 버전 고정(`scikit-image==0.18.1`, `albumentations>=1.0.0`)을 풀고 설치되는 최신 버전을 썼다.
- 실제로 설치된 전체 버전은 `requirements-experiment.txt`에 저장했다(`uv pip freeze` 결과).
- 확인 결과: `torch.cuda.is_available() == True`, GPU 이름 `NVIDIA GeForce RTX 4090`. 이 빌드에는 sm_89 전용 바이너리가 따로 없지만, 같은 8.x 세대인 sm_86 바이너리가 그대로 실행된다. fp16 autocast로 conv2d를 실행해 동작을 확인했다.

### 코드 수정 (최신 라이브러리 호환)

호환성 확인 방법: 모든 모듈을 import하고, 증강 파이프라인, config의 corrupt 목록, MobileNet 생성기 forward(GPU), 판별기, 손실 함수, 검증 지표 계산을 실제로 한 번씩 실행하는 smoke test를 돌렸다. 에러가 나지 않아도 **인자가 조용히 무시되는 경우**를 찾으려고 경고 메시지와 실제 동작(확률 값, 출력)까지 확인했다.

| # | 파일 | 증상 | 원인 | 수정 |
|---|---|---|---|---|
| 1 | `models/models.py` | 검증 단계에서 SSIM 계산 시 `ValueError: win_size exceeds image extent` (학습 중 val에서 멈춤) | scikit-image 0.19부터 `multichannel=True`가 `channel_axis`로 바뀌었고, 최신 버전에서는 옛 인자가 무시되어 (H,W,3) 이미지를 3D 영상으로 해석함 | `SSIM(fake, real, channel_axis=2)` |
| 2 | `aug.py` | `AttributeError: module 'albumentations' has no attribute 'Cutout'` | albumentations 2.x에서 `Cutout` 삭제 | 같은 동작(정확히 `num_holes`개, 크기 `max_h_size×max_w_size`, 0으로 채움)을 하는 `CoarseDropout`으로 옮기는 `_cutout()` 어댑터 추가. config의 옛 인자 이름을 그대로 쓸 수 있음 |
| 3 | `aug.py` | 에러 없음. 하지만 JPEG 품질이 config의 70~90이 아니라 **99~100으로 적용됨**(사실상 JPEG 손상 없음) | albumentations 2.x는 `quality_lower/quality_upper`를 경고만 내고 무시 | `quality_range=(lower, upper)`로 바꿔 주는 `_jpeg()` 어댑터 추가 |
| 4 | `aug.py` | 경고: `Argument(s) 'always_apply' are not valid` | albumentations 2.x에서 `always_apply` 삭제 | `always_apply=True` → `p=1.0`. 확인 결과, 2.x에서도 크롭 기본값이 p=1.0이고 `OneOf`가 고른 변환을 항상 적용하므로 **동작은 원래와 같음**. 경고 제거와 의도 명시가 목적 |
| 5 | `models/losses.py` | 경고: `'pretrained' is deprecated` | torchvision 0.13부터 `weights=` 사용 | `vgg19(weights=VGG19_Weights.IMAGENET1K_V1)`. 원래 `pretrained=True`가 불러오던 것과 같은 가중치 |

수정하지 않고 둔 경고:
- `nn.functional.upsample is deprecated` (`models/fpn_mobilenet.py` 등): `interpolate`와 동작이 같고 경고만 나서 그대로 두었다.
- `ShiftScaleRotate is a special case of Affine`: 동작에 문제가 없어 그대로 두었다.
- `SyntaxWarning: "is" with a literal`: 외부 패키지 `pretrainedmodels`의 `dpn.py`에서 나는 경고다. 이 프로젝트는 DPN을 쓰지 않는다.

### 발견했지만 아직 고치지 않은 것 (해당 단계에서 처리 예정)

라이브러리 버전과 무관한 원본 코드 문제로, 1단계 범위 밖이라 기록만 해 둔다.

- `predict.py`: `__main__`에서 `Fire(main)`이 주석 처리되어 있고, 대신 Windows 경로(`.\dataset1\blur`)를 도는 코드가 들어 있다(업스트림 PR #139에서 들어온 것으로 보임). 명령행 사용법이 README와 다르다. → 2단계
- `models/networks.py`의 `get_generator`가 `fpn_mobilenet`에 `pretrained` 인자를 넘기지 않는다. 그래서 `FPN`이 항상 현재 폴더의 `mobilenetv2.pth.tar`(ImageNet 백본)를 읽으려 한다. → 2단계
- `config/config.yaml`: 데이터 경로가 `D:/deblur/...`(Windows), `g_name: fpn_inception`, `adv_lambda: 0.001`로 되어 있다(논문 값은 0.01). `adv_lambda`는 `train.py` 30, 73, 100, 116행에서 생성기와 판별기 손실에 곱해진다. → 5단계
- `models/losses.py`의 `PerceptualLoss.get_loss`: ImageNet 정규화를 배치의 첫 번째 이미지(`[0]`)에만 적용한다. 배치 크기가 1일 때는 문제가 없지만 2 이상이면 나머지 이미지는 정규화되지 않는다. → 5단계에서 배치 크기를 정할 때 처리

### AI 활용 메모 (1단계)

- 사용자: 환경 조건(Python 3.10, 최신 CUDA 빌드, 버전 고정 해제)과 "에러가 나면 고치라"는 범위를 정했다.
- AI: 환경을 만들고, 최신 라이브러리에서 깨지는 API를 찾아 smoke test로 재현한 뒤 고쳤다. 에러는 아니지만 인자가 조용히 무시되던 문제(#3 JPEG 품질)는 경고 메시지를 따라가 실제 적용된 값을 출력해서 찾았다.

---

## 2단계: 사전학습 가중치 받기와 추론 확인 (2026-12-14)

### 가중치

README에 걸린 Google Drive에서 `gdown`(6.5.2)으로 받았다. 할당량 문제 없이 바로 받아졌다.

| 파일 | 크기 | SHA-256 (앞 16자) | 내용 |
|---|---|---|---|
| `weights/fpn_mobilenet.h5` | 13,505,344 B (13.5 MB) | `6d1b6d9807da3ae8` | `{'model': state_dict}`, 텐서 622개, `module.` 접두사(DataParallel) |
| `weights/fpn_inception.h5` | 244,480,361 B (244 MB) | `0ab85a0419534bca` | 같은 구조, 텐서 2384개 (참고용) |

- 확장자는 `.h5`지만 실제로는 PyTorch pickle 파일이다. torch 2.6부터 `torch.load`의 기본값이 `weights_only=True`로 바뀌었는데, 두 파일 모두 이 설정으로 문제없이 불러와졌다(텐서만 들어 있음).
- 백본(MobileNetV2, Inception-ResNet-v2) 가중치도 체크포인트에 모두 들어 있다.
- `weights/`는 `.gitignore`에 추가했다(원래 `*.h5`로도 무시되지만 폴더 단위로 명시).

### 코드 수정

| # | 파일 | 문제 | 수정 |
|---|---|---|---|
| 1 | `predict.py` | `__main__`에서 `Fire(main)`이 주석 처리되어 있고, 대신 Windows 경로(`.\dataset1\blur`)를 도는 코드가 들어 있어서 README의 `python predict.py IMAGE` 사용법이 동작하지 않음 | `Fire(main)` 복구. 여러 장 처리는 원래 `main`이 glob 패턴으로 지원함(`'test_img/*.png'`). 쓰이지 않는 `get_files()`는 그대로 둠 |
| 2 | `predict.py` | `Predictor(model_name=...)`가 문자열을 그대로 `get_generator`에 넘겨서, 지정하면 오류가 남(`get_generator`는 config dict를 받음) | config의 `model` dict를 복사해 `g_name`만 바꾸도록 수정. `main`에 `--model_name` 인자 추가 |
| 3 | `predict.py`, `models/networks.py`, `models/fpn_inception.py` | `fpn_mobilenet`을 만들 때 항상 현재 폴더의 `mobilenetv2.pth.tar`(ImageNet 백본)를 읽으려 함. `fpn_inception`은 항상 ImageNet 백본을 인터넷에서 받으려 함. 체크포인트에 백본이 이미 들어 있어서 추론 때는 필요 없음 | `get_generator`가 config의 `pretrained`(기본값 `True`, 원래 동작 유지)를 생성기에 넘기도록 함. `FPNInception`에도 `pretrained` 인자 추가. `Predictor`는 `pretrained=False`로 만든 뒤 체크포인트를 불러옴 |
| 4 | `predict.py` | 기본 가중치 경로가 `fpn_inception.h5`(현재 폴더) | `weights/fpn_mobilenet.h5`로 변경. `torch.load`에 `map_location='cpu'` 추가 |
| 5 | `predict.py` | 마스크가 없을 때도 `cv2.imread(None)`을 호출해서 OpenCV 5가 경고를 냄 | 마스크가 있을 때만 읽도록 수정 |
| 6 | `config/config.yaml` | `model.g_name: fpn_inception` | 이 프로젝트의 주 모델에 맞춰 `fpn_mobilenet`으로 변경 |

### 새로 추가한 파일

- `scripts/bench_inference.py`: 이미지당 추론 시간 측정 스크립트. 워밍업 10회 후 50회를 측정하고, 매번 `torch.cuda.synchronize()`로 GPU 작업이 끝날 때까지 기다린다. 시드는 0으로 고정했다.
  - `forward`: 모델 forward만 측정(입력이 이미 GPU에 있음)
  - `end_to_end`: 정규화, 패딩, GPU로 복사, forward, CPU로 복사, 후처리까지 측정(디스크 입출력 제외)

### 결과 (`experiments/step2_inference/`)

입력: `test_img/000027.png` (1280×720 블러 이미지, 저장소에 들어 있는 유일한 샘플). fp32, RTX 4090, torch 2.14.1+cu132.

| 모델 | 입력 (패딩 후) | 파라미터 | forward 중앙값 | end-to-end 중앙값 | FPS (e2e) | 최대 VRAM |
|---|---|---|---|---|---|---|
| fpn_mobilenet | 720×1280 (736×1312) | 3.31 M | 8.97 ms | 36.72 ms | 27.2 | 332 MiB |
| fpn_mobilenet | 480×640 (512×672) | 3.31 M | 7.24 ms | 15.28 ms | 65.4 | 332 MiB |
| fpn_inception (참고) | 720×1280 (736×1312) | 60.93 M | 32.91 ms | 61.60 ms | 16.2 | 851 MiB |
| fpn_inception (참고) | 480×640 (512×672) | 60.93 M | 28.68 ms | 37.77 ms | 26.5 | 851 MiB |

- 480×640은 COCO 이미지 크기에 가깝게 샘플을 줄여서 잰 값이다(4단계 평가 시간 예측용).
- MobileNet은 end-to-end 시간의 대부분이 CPU 전처리·후처리와 복사에 쓰인다(720p 기준 forward 9 ms, 전체 37 ms).
- 결과 이미지: `mobilenet/000027.png`, `mobilenet/000027_side_by_side.png`(입력과 나란히), `inception/000027.png`, 비교 그림 `compare_full.jpg`, `compare_crop.jpg`. 측정값은 `timing.csv`.

### AI 활용 메모 (2단계)

- 사용자: 가중치 파일 ID와 저장 위치를 정하고, 실패하면 멈추라는 조건을 정했다.
- AI: 가중치를 받아 파일 구조와 torch 2.6 이후 `torch.load` 호환성을 확인했다. 추론이 실행되지 않던 원인(PR #139에서 바뀐 `__main__`, `model_name` 처리 오류, 불필요한 ImageNet 백본 로딩)을 찾아 고쳤다. 시간 측정은 GPU 비동기 실행을 고려해 `synchronize` 후 중앙값으로 정리했고, forward만 잰 값과 전체 시간을 나눠서 측정했다.

---

## 3단계: 실험 데이터 만들기 (2026-12-14)

원본 코드는 수정하지 않았다. 새 스크립트만 추가했고, `.gitignore`에 `experiments/data/`를 추가했다(데이터는 스크립트로 똑같이 다시 만들 수 있음).

### 새로 추가한 파일

- `scripts/blur_kernels.py`: 블러 커널 생성과 적용
  - **선형 모션 블러:** 길이 L px, 각도 θ인 직선. 가로 L=11 선이 정확히 11픽셀을 덮도록 정의했다(끝점 ±(L−1)/2).
  - **궤적 블러:** DeblurGAN 1편 공개 코드(`KupynOrest/DeblurGAN`의 `motion_blur/generate_trajectory.py`, `generate_PSF.py`)의 Boracchi & Foi 무작위 카메라 궤적을 그대로 옮겼다. 속도에 대한 Markov 과정으로, 매 스텝마다 가우시안 흔들림, 시작점으로 끌어당기는 구심력, 드물게 큰 흔들림이 더해진다. 스텝 수는 2000이고, `expl`은 원본과 같은 목록 {0.01, 0.009, 0.008, 0.007, 0.005, 0.003}에서 무작위로 고른다.
  - **원본과 다른 점 1, 커널 중심:** 원본은 궤적의 bounding box를 캔버스 가운데에 놓는다. 여기서는 커널의 **무게중심을 정확히 중앙 픽셀**에 놓았다. 그렇지 않으면 블러 이미지가 통째로 밀려서 PSNR이 부당하게 낮아지고, 탐지 GT 박스와도 어긋난다. 점 하나를 블러해 확인한 결과 위치 오차는 0.05px 이하였다.
  - **원본과 다른 점 2, 강도 조절:** 원본은 노출 비율(경로의 1/10, 1/2, 1)도 무작위로 고른다. 여기서는 노출을 1로 고정하고, 강도는 궤적 길이 `max_len` 하나로만 조절한다.
  - 두 커널 모두 같은 방식으로 그린다. 경로를 시간에 따라 균일하게 샘플링한 점을 bilinear로 격자에 뿌리고 합이 1이 되게 정규화한다. 블러는 진짜 convolution(커널 뒤집기), 테두리는 reflect로 처리하고, sRGB 값에 바로 적용한다. 노이즈는 추가하지 않았다.
- `scripts/make_datasets.py`: 분할, fine-tuning셋, 보정, 평가셋 생성(`--stage all|split|ft|calib|eval`). 모든 무작위성은 `--seed 0`과 COCO 이미지 ID에서 나오므로 같은 명령으로 같은 파일이 다시 만들어진다.
- `scripts/plot_step3.py`: 보정 곡선과 블러 예시 그림.

### 데이터 (`experiments/data/`)

- **원본:** COCO val2017 이미지 5000장과 `instances_val2017.json`(images.cocodataset.org에서 받음). 압축 해제 때 필요한 파일만 꺼냈다.
- **분할** (`splits.json`, 시드 0, 서로 겹치지 않음을 assert로 확인):

| 분할 | 장수 | 규칙 |
|---|---|---|
| eval | 1000 | 박스가 1개 이상(crowd 제외) 있는 4952장 중 무작위 |
| finetune | 3000 | 나머지에서 무작위(박스가 없는 37장 포함. 디블러 학습에는 박스가 필요 없음) |
| calib | 200 | 나머지에서 무작위. 궤적 강도 보정에만 사용하고 평가에는 쓰지 않음 |

- **평가용 COCO 어노테이션:** `annotations/instances_eval1000.json`(이미지 1000장, 어노테이션 7662개, 그중 crowd 제외 7574개).
- **fine-tuning셋** (`ft3000/blur`, `ft3000/sharp`, `meta.csv`): 선형 블러만 썼다. 이미지마다 L은 5~25px 정수 균등분포, 각도는 0~180° 균등분포. 평균 L은 14.91px, 블러 PSNR 평균은 23.34dB(최소 13.68, 최대 41.94). 선명 이미지는 원본 JPEG를 디코딩한 그대로 PNG로 저장했다. `PairedDataset`이 파일 이름순으로 짝을 짓도록 두 폴더의 파일 이름을 똑같이 맞췄다.
- **평가셋** (`eval1000/{sharp,linear_mid,linear_strong,traj_mid,traj_strong}`, `meta.csv`, `kernels.npz`): 한 이미지 안에서 중과 강은 각도(선형)와 궤적의 무작위 값(궤적)을 똑같이 쓰고 강도만 다르게 했다. 그래서 단계 간 비교에서 블러 모양의 차이가 섞이지 않는다.

### 강도 단계와 궤적 커널 크기 보정

- **선형 블러 강도:** 중 L=11px, 강 L=21px. 둘 다 fine-tuning 범위(5~25px) 안이다.
- **궤적 블러 강도:** calib 200장에서 `max_len`을 4~100px 구간에 2px 간격으로 적용해 평균 블러 PSNR 곡선을 구했다. 그다음 각 단계의 선형 블러 평균 PSNR과 같아지는 `max_len`을 선형 보간으로 찾았다. 평균 PSNR은 이미지별 PSNR(dB)의 평균이다.
- **같은 이미지로 곡선 비교:** 같은 시드는 어떤 `max_len`에서도 같은 무작위 값을 쓰므로, 곡선의 모든 점이 같은 궤적 모양으로 계산된다.

| 단계 | 선형 L | 보정된 궤적 max_len | 보정셋 목표 PSNR (선형) | **평가셋 선형 PSNR** | **평가셋 궤적 PSNR** | 차이 | 커널 실제 크기 평균 (선형 / 궤적) |
|---|---|---|---|---|---|---|---|
| 중 | 11 px | 22.6 px | 23.82 dB | 23.92 ± 3.57 dB | 23.95 ± 3.78 dB | +0.03 dB | 10.6 / 10.2 px |
| 강 | 21 px | 67.8 px | 21.63 dB | 21.72 ± 3.20 dB | 21.70 ± 3.43 dB | −0.02 dB | 19.8 / 20.5 px |

- ± 뒤의 값은 이미지 간 표준편차다. 커널 실제 크기는 최댓값의 0.1% 이상인 값들의 bounding box 긴 변이다.
- 궤적은 구심력 항 때문에 길이가 길어질수록 말려들어서, 실제로 퍼지는 크기는 길이보다 훨씬 천천히 커진다. 그래서 같은 PSNR에 필요한 궤적 길이가 선형 L보다 길다(중 약 2배, 강 약 3배). 그런데도 실제로 퍼지는 크기는 선형과 비슷하게 맞춰졌다.
- 참고로 강 단계의 `max_len` 67.8px은 DeblurGAN 1편의 기본값(`max_len=60`, 캔버스 64)과 비슷한 수준이다.

### 결과 그림 (`experiments/step3_data/`)

- `calibration_curve.png`: `max_len`에 따른 궤적 블러 평균 PSNR과 선형 목표선, 보정된 지점.
- `blur_examples.png`: 평가셋 예시 3장 × (선명, 선형-중, 궤적-중, 선형-강, 궤적-강). 커널은 공통 캔버스에 올려서 실제 크기 비율을 유지한 채 함께 표시했다.
- `eval_blur_summary.csv`, `calibration.json`: 위 표의 원본 수치.
- 이 환경에는 한글 폰트가 없어서 그림 안의 글자는 영어로 넣었다.

### AI 활용 메모 (3단계)

- 사용자: 분할 크기, 블러 종류와 강도 범위, "같은 단계끼리 PSNR을 맞추라"는 공정성 기준을 정했다.
- AI: DeblurGAN 1편 공개 코드를 바탕으로 궤적 생성을 옮기고, 실험에 맞게 두 가지를 바꾼 이유(위치 이동 방지, 강도를 한 변수로 조절)를 기록했다. 보정을 평가 이미지가 아닌 별도의 200장으로 하자고 제안했고, 단계 간 공정성을 위해 같은 이미지에서는 중과 강이 같은 블러 모양을 쓰도록 설계했다. 강도 값(중 11px, 강 21px)은 AI가 학습 범위 안에서 고른 값이다. 이 값은 `--lin_mid`, `--lin_strong` 인자로 바꿀 수 있다.

---

## 4단계: 평가 스크립트 (2026-12-14)

원본 코드는 수정하지 않았다. `predict.Predictor`를 그대로 감싸서 원본과 같은 전처리·후처리로 복원한다.

### 추가 설치

- `pycocotools` 2.0.11, `lpips` 0.1.4, `ultralytics` 8.4.236, `matplotlib` 3.10.9
- ultralytics는 의존성으로 `opencv-python`을 설치하려 한다. 이미 있는 `opencv-python-headless`와 같은 `cv2` 폴더를 써서 충돌하므로, ultralytics는 `--no-deps`로 설치하고 나머지 의존성(polars, psutil, ultralytics-thop, nvidia-ml-py)만 따로 설치했다. 스크립트에서는 `YOLO_AUTOINSTALL=False`로 ultralytics가 패키지를 몰래 설치하지 못하게 했다.
- ultralytics의 익명 사용 통계 전송을 껐다(`settings.update({'sync': False})`).
- 탐지기: `weights/yolo11n.pt`(ultralytics 공식 릴리스, 5.6MB). YOLO 클래스 80개의 이름이 COCO 카테고리를 ID 순으로 정렬한 이름과 모두 일치함을 확인했다. 그래서 YOLO 클래스 i는 i번째 COCO 카테고리 ID로 대응시킨다.

### 새로 추가한 파일

- `scripts/evaluate.py`: (복원 모델 또는 복원 없음) × (조건: sharp, linear_mid, linear_strong, traj_mid, traj_strong)을 평가한다. 결과는 `experiments/eval/results.csv`에 한 행씩 쌓는다. 같은 (model_tag, condition)을 다시 실행하면 그 행만 바뀐다.
  - 이미지별 지표: `per_image/<tag>__<cond>.csv`
  - 탐지 결과(COCO 형식): `detections/<tag>__<cond>.json`
  - 복원 이미지: `restored/<tag>/<cond>/` (용량이 커서 git 제외)
- `scripts/plot_eval_examples.py`: 조건별 예시 비교 그림(`experiments/eval/figures/`).
  - `restore_<cond>.png`: 가장 큰 물체 주변을 자른 영역과 PSNR/LPIPS
  - `detect_<cond>.png`: 전체 이미지와 YOLO 박스
  - 열은 `restored/`에 있는 모델을 자동으로 찾아서 만든다.

### 지표 정의

| 지표 | 정의 |
|---|---|
| PSNR | 선명 원본 대비, 전체 이미지 RGB uint8, 10·log10(255²/MSE). 이미지별로 구한 뒤 평균 |
| SSIM | `skimage.metrics.structural_similarity`, Wang et al. 설정(가우시안 창 σ=1.5, `use_sample_covariance=False`, `data_range=255`, `channel_axis=2`). 이미지별로 구한 뒤 평균 |
| LPIPS | LPIPS v0.1, AlexNet, 입력은 [−1, 1] 범위. 이미지별로 구한 뒤 평균(낮을수록 좋음) |
| mAP50-95, mAP50, mAP small/medium/large | pycocotools `COCOeval` bbox의 `stats[0]`, `[1]`, `[3]`, `[4]`, `[5]`. 평가 이미지 1000장 |
| AR100 | `COCOeval` `stats[8]`. COCO 방식의 recall(IoU 0.50:0.95 평균, 이미지당 최대 100개) |
| Precision, Recall (`precision_c025`, `recall_c025`) | COCOeval의 매칭 결과에서 IoU 0.5, 면적 전체, 이미지당 최대 100개 조건으로 계산. **score ≥ 0.25**인 예측만 센다. 클래스를 모두 합친 micro 평균: P = TP/(TP+FP), R = TP/(crowd 제외 GT 수). crowd나 ignore로 매칭된 예측은 COCOeval처럼 제외 |
| 디블러링 시간 | `deblur_fwd_ms`는 모델 forward만(입력이 이미 GPU에 있음). `deblur_e2e_ms`는 정규화, 패딩, GPU 복사, forward, CPU 복사, 후처리까지(디스크 입출력 제외). 둘 다 `torch.cuda.synchronize()`로 측정 |

- YOLO 설정은 COCO 평가 관례를 따랐다: `imgsz=640`, `conf=0.001`, NMS `iou=0.7`, `max_det=300`, fp32, 이미지 한 장씩 처리.
- 시드는 0으로 고정했고 cuDNN은 deterministic으로 설정했다.
- Precision/Recall은 pycocotools가 직접 주지 않는다. 사용자는 "pycocotools로 P/R"을 요청했고, 기준(conf 0.25, IoU 0.5, micro 평균)은 AI가 정했다. conf 0.25는 ultralytics `predict`의 기본값이다. 조건마다 같은 고정 기준을 쓰므로 비교가 공정하다.
- `Predictor._postprocess`는 원본 코드대로 소수점을 반올림하지 않고 버려서 uint8로 바꾼다. 이 때문에 PSNR이 아주 조금(28dB 근처에서 약 0.01dB) 낮아질 수 있지만, 모든 모델에 똑같이 적용되므로 그대로 두었다.

### 기준 결과 (`experiments/eval/results.csv`)

조건: 평가 이미지 1000장, yolo11n, RTX 4090. 모든 수치는 `results.csv`에서 그대로 옮겼다.

| 모델 | 조건 | PSNR | SSIM | LPIPS↓ | mAP50-95 | mAP50 | mAP S / M / L | P@.25 | R@.25 | AR100 |
|---|---|---|---|---|---|---|---|---|---|---|
| 복원 없음 | sharp | – | – | – | 0.3933 | 0.5488 | 0.1780 / 0.4405 / 0.5857 | 0.7329 | 0.4938 | 0.5547 |
| 복원 없음 | linear_mid | 23.92 | 0.6722 | 0.4127 | 0.2173 | 0.3189 | 0.0501 / 0.2277 / 0.4105 | 0.6843 | 0.2905 | 0.3629 |
| 복원 없음 | linear_strong | 21.72 | 0.5758 | 0.5244 | 0.0871 | 0.1396 | 0.0132 / 0.0869 / 0.1935 | 0.5841 | 0.1394 | 0.1807 |
| 복원 없음 | traj_mid | 23.95 | 0.6552 | 0.3836 | 0.2983 | 0.4336 | 0.0966 / 0.3366 / 0.5007 | 0.7163 | 0.3797 | 0.4545 |
| 복원 없음 | traj_strong | 21.70 | 0.5582 | 0.5215 | 0.1896 | 0.2863 | 0.0346 / 0.2089 / 0.3584 | 0.6767 | 0.2470 | 0.3122 |
| 사전학습 MobileNet | linear_mid | 25.73 | 0.7453 | 0.2681 | 0.3386 | 0.4826 | 0.1212 / 0.3818 / 0.5457 | 0.7276 | 0.4253 | 0.4979 |
| 사전학습 MobileNet | linear_strong | 23.57 | 0.6548 | 0.3571 | 0.2515 | 0.3720 | 0.0627 / 0.2577 / 0.4569 | 0.6888 | 0.3223 | 0.4052 |
| 사전학습 MobileNet | traj_mid | 24.99 | 0.7013 | 0.2696 | 0.3425 | 0.4838 | 0.1287 / 0.3788 / 0.5531 | 0.7256 | 0.4308 | 0.5019 |
| 사전학습 MobileNet | traj_strong | 22.31 | 0.5794 | 0.3906 | 0.2419 | 0.3541 | 0.0602 / 0.2762 / 0.4373 | 0.7045 | 0.2993 | 0.3802 |

- **파이프라인 검증:** 선명 원본의 mAP50-95는 0.3933이다. ultralytics가 공개한 yolo11n의 COCO val2017(5000장) mAP50-95는 39.5로, 1000장 부분집합에서도 거의 같은 값이 나왔다.
- **디블러링 시간:** 사전학습 MobileNet, 조건 4개 평균. forward 8.1~8.5ms, end-to-end 14.2~14.4ms(평균). YOLO 추론은 이미지당 10~12ms.
- **복원 이미지:** 1.6GB(조건 4개 × 1000장).

---

## 5단계: 질문 B용 fine-tuning 준비 (2026-12-14)

### 원본 코드 조사 결과

- **사전학습 가중치로 이어 학습:** 지원하지 않았다. `train.py`는 ImageNet 백본(`mobilenetv2.pth.tar`)으로만 초기화한다. → `model.pretrained_weights` 옵션을 추가했다.
- **adversarial loss 가중치:** config의 `model.adv_lambda`이고, `train.py`에서 두 군데에 곱해진다.
  - 생성기: `loss_G = loss_content + adv_lambda * loss_adv`
  - 판별기: `loss_D = adv_lambda * loss_d`. Adam은 손실의 스케일에 거의 영향을 받지 않아서, 판별기 쪽 곱은 사실상 효과가 없다.
- **원저자 config 이력:** `git fetch --unshallow`로 전체 이력을 받아 확인했다. 원저자 커밋(2019)의 config는 처음부터 끝까지 `adv_lambda: 0.001`, `disc_loss: wgan-gp`, `lr: 0.0001`, `batch_size: 1`(초기 일부는 8)이었다. PR #139(`7fdac82`)가 `lr: 0.01`, `num_epochs: 10`으로 바꿨는데, 그 커밋 메시지에 "에폭이 너무 적고 학습률이 너무 커서 효과가 나빴다"고 적혀 있다.
- **논문과의 차이:** 논문은 L_G = 0.5·L_p + 0.006·L_X + **0.01**·L_adv이고, adversarial 손실은 **RaGAN-LS**다. 코드의 기본값(WGAN-GP, 0.001)과 다르다. content loss(`PerceptualLoss`)는 0.5·MSE + 0.006·VGG19 conv3_3로 논문과 같다.
- **공개 가중치를 만든 설정:** README에 나와 있지 않아서 알 수 없다.

### 코드 수정

| # | 파일 | 내용 | 이유 |
|---|---|---|---|
| 1 | `train.py` | `model.pretrained_weights`: 생성기 전체 체크포인트 불러오기 | fine-tuning 시작점 |
| 2 | `train.py` | `adv_lambda == 0`이면 판별기를 만들지도, 학습하지도 않음(`no_gan`) | 사용자 요청. 쓸모없는 계산 제거 |
| 3 | `train.py` | `amp: true`: fp16 autocast와 GradScaler 하나를 G와 D가 같이 씀(D step → G step → update) | 사용자 요청(속도) |
| 4 | `models/losses.py` | WGAN-GP의 gradient penalty는 AMP에서도 fp32로 계산 | 이중 미분을 fp16으로 하면 불안정해서. RaGAN-LS에는 영향 없음 |
| 5 | `train.py` | `seed`: python, numpy, torch 시드 고정. DataLoader에는 전용 `torch.Generator`를 씀 | 판별기 초기화처럼 전역 난수를 쓰는 일이 있어도 세 실험의 데이터 순서가 같게 하려고. 확인 결과 전역 난수를 더 써도 배치가 똑같았음 |
| 6 | `train.py`, `aug.py`, `dataset.py` | 워커마다 albumentations `Compose`의 시드를 다시 줌(`worker_init_fn`). `get_transforms(seed=)` 추가 | **albumentations 2.x는 전역 시드를 무시하고 `Compose`의 자체 난수만 쓴다.** fork된 워커들은 같은 난수 상태를 복사해서 똑같은 크롭과 뒤집기를 반복한다. 확인 결과 같은 이미지를 워커 4개로 8번 뽑았을 때 다른 크롭이 2개뿐이었고, 수정 후 8개 모두 달라졌다 |
| 7 | `train.py` | `warmup_num: 0`이면 처음부터 백본도 학습 | 원래는 백본이 `__init__`에서 얼려지고 `epoch == warmup_num (> 0)`일 때만 풀려서, 0이면 영원히 얼어 있었다 |
| 8 | `models/losses.py` | `PerceptualLoss`: ImageNet 정규화를 배치 전체에 적용 | 원래는 `[0]`번 이미지에만 적용했다. 배치 크기 1에서는 원래와 값이 같음을 확인했다(2.21398783 = 2.21398783) |
| 9 | `models/losses.py` | VGG 파라미터를 `requires_grad=False`로 설정 | 원래는 매 step마다 쓰이지 않는 VGG gradient가 계속 쌓였다. 학습 결과는 같고 낭비만 없앰 |
| 10 | `aug.py`, `dataset.py` | `corrupt: []`(빈 목록)이면 추가 손상을 끔 | 원래는 빈 목록을 넣으면 `OneOf([])`에서 오류가 났다 |
| 11 | `train.py` | `output_dir`: 체크포인트, tensorboard, 로그 저장 위치(기본값 `.`은 원래와 같음). 실제로 쓴 config를 `config_used.yaml`로 저장 | 실험별로 정리하려고 |
| 12 | `train.py` | loss 기록: `train_iter_log.csv`(매 iteration), `train_epoch_log.csv`(에폭마다 train/val 평균, 소요 시간) | loss 곡선 그리기(사용자 요청) |
| 13 | `train.py` | `--max_iters N`: N iteration만 돌리고 검증 1회 후 시간, VRAM, 예상 소요 시간을 출력(`benchmark.csv`) | 사용자 요청(100 iteration 시험) |
| 14 | `train.py` | epoch 루프 종료 조건 `i > epoch_size` → `i >= epoch_size` | 원래는 `train_batches_per_epoch`를 지정하면 배치를 1개 더 돌았다 |
| 15 | `train.py` | 시드를 지정하면 검증 DataLoader는 섞지 않고 마지막 배치도 버리지 않음 | 에폭마다 같은 검증 이미지 전체로 비교하려고 |

새 config 키가 없으면 원래 동작을 유지한다(7, 14번은 원래 동작의 버그 수정).

### fine-tuning config

`config/finetune_mobilenet_adv{0,0.01,0.1}.yaml`. 세 파일은 `adv_lambda`와 실험 이름(출력 폴더)만 다르다(`diff`로 확인).

| 항목 | 값 | 근거 |
|---|---|---|
| 데이터 | `ft3000`을 파일 이름 해시로 나눔. 학습 2694장, 검증 306장 | 원래 `bounds` 방식 그대로 |
| 크롭 | 256 무작위(검증은 가운데) | 사용자 요청 |
| 증강 | 좌우 뒤집기만(`scope: weak`), 추가 손상 없음(`corrupt: []`) | 학습 블러를 선형 모션 블러로만 통제. 원래 config의 corrupt에는 `motion_blur`, `median_blur`, `cutout`, `jpeg` 등이 있어서 다른 블러가 섞인다 |
| 손실 | content(0.5·MSE + 0.006·VGG) + λ·RaGAN-LS, 판별기는 double_gan(patch + full) | 논문 형식. λ만 0 / 0.01 / 0.1로 바꿈 |
| 최적화 | Adam lr 1e-4 → linear decay로 1e-7, 배치 8 | 원저자 config의 lr과 같음. 배치는 속도 때문에 8(원저자는 주로 1, instance norm이라 배치 통계와 무관) |
| 백본 | 처음부터 함께 학습(`warmup_num: 0`) | 모든 가중치가 체크포인트에서 오므로 |
| AMP | fp16 | 사용자 요청 |
| 에폭 | 25(시험 결과를 보고 확정) | 사용자 범위 20~30 |

### 100 iteration 시험 (`experiments/train/bench_adv*/benchmark.csv`)

| 실험 | s/iter (평균) | 데이터 대기 | 최대 VRAM (allocated / reserved) | 에폭당 iteration | 검증 1회 | 20 / 25 / 30 에폭 예상 |
|---|---|---|---|---|---|---|
| adv 0.01 (판별기 있음) | 0.1105 | 0.4 ms | 1.76 / 1.83 GiB | 336 | 3.3 s | 13.5 / 16.8 / 20.2 분 |
| adv 0 (판별기 없음) | 0.0763 | 0.3 ms | 1.19 / 1.25 GiB | 336 | 2.8 s | 9.5 / 11.8 / 14.2 분 |

- adv 0.1은 계산량이 adv 0.01과 같다.
- 세 실험 합계: 20에폭 약 37분, 25에폭 약 45분, 30에폭 약 55분.
- 처음 10 iteration은 워밍업으로 보고 시간 측정에서 뺐다.
- 시험 중 loss 상태:
  - 두 실험 모두 NaN 없음.
  - content loss는 0.440(처음 20회)에서 0.376(마지막 20회)으로 내려감.
  - λ=0.01일 때 adversarial 항은 생성기 loss의 약 3%(0.012).
  - 두 실험의 처음 20 iteration 값이 같다. 시드 고정과 데이터 순서가 같다는 것을 확인했다.

### AI 활용 메모 (5단계)

- 사용자: 비교할 가중치(0 / 0.01 / 0.1), "가중치 외에는 모든 설정이 같아야 한다", 100 iteration 시험 후 확인받기를 정했다.
- AI: 원저자 config 이력을 추적해서 코드 기본값(WGAN-GP, 0.001)과 논문(RaGAN-LS, 0.01)의 차이, PR #139의 학습률 변경을 찾았다. 학습 코드에서 숨은 문제 네 가지(albumentations 워커 난수 중복, `warmup_num: 0` 백본 고정, perceptual loss 정규화, VGG gradient 누적)를 찾아 재현한 뒤 고쳤다. 공정한 비교를 위해 데이터 순서가 판별기 유무와 상관없게 만들었다. 손실 형태(RaGAN-LS), 배치 크기(8), 증강 제거는 AI가 제안한 설정이라 사용자 확인이 필요하다.

### 사용자 결정 기록

- (4단계 후) 질문 C 표에 **"메운 비율" = (모델 − 복원 없음) / (선명 − 복원 없음)**을 추가하기로 했다. PSNR을 맞췄는데도 복원 없는 상태의 mAP가 궤적 블러에서 더 높아서(개선할 여지가 작아서), mAP 향상 폭만으로 비교하면 이 차이에 영향을 받기 때문이다. → 6단계에서 반영.

### fine-tuning 학습 결과 (2026-12-14, 사용자 확인 후 실행)

사용자가 위 설정(RaGAN-LS, 25 에폭, 배치 8, 좌우 뒤집기만)을 확인한 뒤, adv 0 → 0.01 → 0.1 순서로 학습했다. 세 실험 모두 오류나 NaN 없이 끝났다.

| 실험 | 시작 → 끝 (소요) | val PSNR (1 → 25 에폭) | val SSIM | val content loss | train content loss | train λ·L_adv | train D loss (λ 곱함) |
|---|---|---|---|---|---|---|---|
| ft_adv0 | 08:55:52 → 09:09:23 (13.5분) | 22.1049 → 22.8006 | 0.6297 → 0.6658 | 0.3827 → 0.3305 | 0.3506 → 0.2753 | 0 | 0 |
| ft_adv0.01 | 09:09:23 → 09:27:33 (18.2분) | 22.0935 → 22.7884 | 0.6300 → 0.6650 | 0.3826 → 0.3316 | 0.3506 → 0.2761 | 0.0191 → 0.0386 | 0.0064 → 0.0002 |
| ft_adv0.1 | 09:27:33 → 09:45:42 (18.2분) | 21.7004 → 22.2994 | 0.6126 → 0.6346 | 0.3982 → 0.3742 | 0.3553 → 0.3138 | 0.1628 → 0.3692 | 0.0742 → 0.0048 |

- 값은 `experiments/train/<run>/train_epoch_log.csv`의 첫 에폭과 마지막 에폭 평균이다.
- val은 ft3000의 검증 306장을 256 가운데 크롭한 것이다.
- 세 실험 모두 val PSNR이 가장 높은 에폭이 마지막(25번째)이라서, `best_*.h5`와 `last_*.h5`가 같은 에폭이다. 6단계 평가에는 `last_*.h5`를 쓴다. 검증 PSNR로 체크포인트를 고르면 PSNR 쪽으로 치우칠 수 있어서, 처음부터 "고정된 학습량의 마지막 체크포인트"를 쓰기로 정했다.
- loss 곡선: `experiments/train/loss_curves_all.png`(세 실험 겹침), `experiments/train/<run>/loss_curves.png`(실험별). 그래프를 만든 스크립트는 `scripts/plot_training.py`다.
  - iteration 곡선은 50 iteration 이동평균이다.
  - 원본 값은 `train_iter_log.csv`에 있다.

---

## 5-2단계: BatchNorm 통계 불일치 발견과 수정 (2026-12-14)

### 무엇이 잘못됐나 (AI가 제안한 설정의 오류)

5단계에서 AI는 "생성기가 instance norm이라 배치 크기가 정규화와 무관하다"고 보고 배치 크기 8을 제안했다. **이 판단은 틀렸다.** 생성기의 FPN 부분(5개 층)은 InstanceNorm이지만, **MobileNetV2 백본에는 BatchNorm2d가 52개** 있다.

- 원본 `predict.py`(그리고 이를 감싼 평가)는 "GAN 추론은 train 모드여야 한다"는 주석대로 생성기를 train 모드로 둔 채 이미지 **1장씩** 넣는다. 그래서 BatchNorm은 **그 이미지 한 장의 통계**로 정규화한다.
- 원저자 config의 배치 크기는 1이었으므로, 공개된 가중치는 학습과 추론 모두 "이미지 1장 통계"로 일관되어 있었다.
- 이번 fine-tuning은 배치 8로 학습해서, 백본 BatchNorm이 **8장을 합친 통계**에 맞춰졌다. 그런데 평가는 1장씩 하므로 **학습과 평가의 조건이 달라졌다.**

### 어떻게 발견했나

6단계 평가에서 fine-tuning 모델이 학습에 쓴 선형 블러에서도 사전학습 모델보다 PSNR이 낮게 나왔다(linear_mid 25.73 → 25.07). 학습 중 검증 PSNR은 올랐기 때문에 원인을 하나씩 확인했다.

| 확인한 가설 | 결과 |
|---|---|
| 채널 순서(학습 데이터는 BGR, 추론은 RGB) | 영향 0.04dB 이하. 원인 아님 |
| 증강이 블러 이미지와 정답에 다르게 적용됨 | 200회 중 0회 불일치. 원인 아님 |
| 추론의 0 패딩(+32px) | 영향 0.3dB 이하이고 두 모델에 비슷함. 원인 아님 |
| **배치 크기에 따른 BatchNorm 통계** | **원인.** 같은 96개 크롭에서 측정한 결과는 아래 표와 같다 |

| 모델 (train 모드) | 1장씩 넣었을 때 | 8장씩 넣었을 때 |
|---|---|---|
| 사전학습 | 24.97 dB | 19.60 dB |
| ft_adv0 (v1, 배치 8 통계로 학습) | 24.74 dB | 24.92 dB |

- 사전학습 모델은 1장 통계에 맞춰져 있고, v1 fine-tuning 모델은 8장 통계에 맞춰져 있다.
- 그 결과 v1 학습은 시작부터 생성기가 잘못된 통계로 동작했다. 100 iteration 시험에서 학습 크롭 PSNR이 20.2dB에서 시작한 것도 이 때문이다.
- 그래서 v1 모델은 평가(1장씩)에서 불리하다. 특히 사전학습 모델과의 비교(질문 B의 사전학습 행, 질문 C 전체)가 왜곡된다.

### 수정

- `models/networks.py`에 `PerSampleBatchNorm2d`와 `convert_bn_to_per_sample()`를 추가했다. train 모드에서 **샘플마다 자기 통계로** 정규화한다.
  - 배치 크기 1의 train 모드 BatchNorm은 같은 weight/bias를 쓰는 instance normalization과 수학적으로 같다.
  - 그래서 배치 8의 속도를 유지하면서 "배치 1로 학습"과 똑같이 동작한다.
  - 파라미터와 버퍼가 `nn.BatchNorm2d`와 같아서 체크포인트를 그대로 `predict.py`로 불러올 수 있다.
- `train.py`: `model.bn_per_sample: true`이면 생성기의 BatchNorm2d를 모두(52개) 바꾼다.
- 세 config에 `bn_per_sample: true`를 추가했다. 세 파일은 여전히 `adv_lambda`와 실험 이름만 다르다.
- **검증:** 사전학습 가중치에서 TF32를 끄고 비교했다.
  - "바꾼 모델에 8장을 한 번에" vs "원래 모델에 1장씩"의 최대 차이는 3.1e-6으로 같다.
  - TF32를 켜면(기본값) 평균 차이가 2.9e-4로, 연산 정밀도 수준이다. 원래 BatchNorm의 8장 대 1장 차이(평균 9.8e-2)보다 300배 이상 작다.
- **50 iteration 확인:** 학습 크롭 PSNR이 처음부터 25.9dB(v1은 20.2dB), content loss는 0.27(v1은 0.44)에서 시작했다. 속도는 0.108초/iter로 같다.

### v1 결과 보관

잘못된 조건으로 학습한 결과는 지우지 않고 이름을 바꿔 보관했다.
- 학습: `experiments/train/v1_bnbatch8/ft_adv*`
- 평가: `results.csv`의 `model_tag`를 `ft_adv*_v1bn8`로 변경. `restored/`, `per_image/`, `detections/`, 로그 파일 이름도 같이 바꿨다.
- 최종 결과(RESULTS.md)에는 수정 후 다시 학습한 모델만 쓴다.

### AI 활용 메모 (5-2단계)

- AI가 정규화 층의 종류를 확인하지 않고 배치 크기를 제안해서 생긴 오류다. 사용자는 5단계에서 이 설정을 확인했지만, 근거("instance norm이라 무관")가 AI의 잘못된 설명이었다.
- 평가 결과의 이상한 점(학습한 블러에서 PSNR 하락)을 그냥 보고하지 않고, 가설 네 가지를 하나씩 실험으로 확인해서 원인을 찾았다. 수정은 수치로 같음을 검증한 뒤 적용했다.

---

## 5-3단계: BatchNorm 수정 후 재학습 (방향 전환으로 중단, 2026-12-14)

사용자 확인 후 `bn_per_sample: true` 설정으로 adv 0 → 0.01 → 0.1 순서로 다시 학습했다. 학습 도중 교수님 미팅에서 연구 방향이 바뀌어, 사용자 지시로 학습을 중단했다(아래 "방향 전환" 절). 결과는 지우지 않고 그대로 두었다.

| 실험 | 진행 | 소요 | val PSNR (첫 에폭 → 마지막 에폭) | val PSNR 최고 (에폭) |
|---|---|---|---|---|
| ft_adv0 | 25/25 에폭 완료 | 14.4분 | 22.8133 → 22.9604 | 23.0069 (20) |
| ft_adv0.01 | 25/25 에폭 완료 | 17.8분 | 22.7925 → 22.9963 | 23.0225 (20) |
| ft_adv0.1 | **4/25 에폭에서 중단** | 3.0분 | 22.4661 → 22.0660 | 22.4661 (0) |

- 값은 `experiments/train/ft_adv*/train_epoch_log.csv`에서 계산했다(소요 = 에폭별 `train_s + val_s`의 합, 에폭 번호는 0부터).
- 세 모델 모두 1000장 평가는 하지 않았다. 그래서 `results.csv`에 `ft_adv0`, `ft_adv0.01`, `ft_adv0.1` 행은 없다(무효 처리한 `*_v1bn8` 행만 있다).
- `experiments/eval/summary/`(question_B/C)와 `experiments/eval/figures/`의 파일은 **v1(무효) 모델로 만든 것**이다. 이름을 `_v1bn8`로 바꾸기 전에 생성했다.
- 6단계용으로 미리 만든 스크립트는 실행하지 않은 채 남겨 두었다: `scripts/run_step6.sh`(세 모델 평가 → 표·그래프), `scripts/make_results_md.py`(CSV → RESULTS.md 표). `scripts/plot_eval_examples.py`에는 그릴 모델을 고르는 `--models` 인자를 추가했다(기본값에서 `*_v1bn8` 제외).

### git 보관

- 이 시점의 상태를 `experiment` 브랜치에 커밋했다(메시지: `archive: fine-tuning experiments before direction change`).
- 커밋에서 뺀 것(디스크에는 그대로 있음, `.gitignore`에 추가):
  - `experiments/eval/detections/`: YOLO 탐지 원본 JSON(조건당 약 13MB, 지금까지 263MB). `scripts/evaluate.py`를 다시 실행하면 같은 파일이 나온다.
  - `events.out.tfevents.*`: TensorBoard 기록(실험당 약 16MB). 같은 값이 `train_iter_log.csv`, `train_epoch_log.csv`에 있다.
- 원래부터 제외된 것: `*.h5` 체크포인트, `weights/`, `experiments/data/`, `experiments/eval/restored/`.

---

## 교수님 피드백으로 방향 전환: 학습 대신 테스트 조건 분석 (2026-12-14)

### 바뀐 내용

- 교수님 미팅에서 연구 방향이 바뀌었다. **모델 학습과 loss 수정(질문 B, λ fine-tuning)은 하지 않는다.** 공개 사전학습 가중치만 쓰고, **테스트 조건을 바꿔 가며 YOLO 탐지가 얼마나 회복되는지** 분석한다.
- 이후 실험은 모두 추론만 한다.
- 새 질문
  - **질문 1:** 블러 강도(5단계)·블러 종류(선형/궤적)·디블러링 방법(복원 없음 / DeblurGAN v1 / v2-MobileNet / v2-Inception)에 따른 탐지 회복.
  - **질문 2:** 블러(중간 강도) 다음에 센서 노이즈(salt & pepper, Gaussian)를 더했을 때, 처리 방법(복원 없음 / v2-MobileNet / median 3×3 후 v2-MobileNet)에 따른 탐지 회복.
- 평가 이미지(1000장), 평가 스크립트, 지표, "메운 비율" 정의는 그대로 쓴다.

### 정리한 것

- 진행 중이던 재학습(5-3단계)을 중단했다. ft_adv0, ft_adv0.01은 25 에폭을 마쳤고 ft_adv0.1은 4 에폭에서 멈췄다. 결과는 지우지 않았다.
- 방향 전환 전 상태를 커밋했다: `60c9b52 archive: fine-tuning experiments before direction change`. 새 작업은 이 커밋 위에서 같은 `experiment` 브랜치로 이어 간다.
- 이 저장소에는 git 작성자 정보가 없어서, 저장소 로컬 설정(`git config user.name/user.email`)으로 사용자 계정을 넣었다.

### 질문 1용 5단계 블러 보정 (`scripts/make_datasets.py`에 `calib5`, `eval5` 단계 추가)

기존 단계(`split`, `ft`, `calib`, `eval`)와 기존 데이터는 바꾸지 않았다. 보정 방식은 3단계와 같다.
1. 보정용 200장(평가 이미지와 겹치지 않음)에 커널 크기 격자의 블러를 건다.
2. 크기마다 이미지별 PSNR의 평균을 구한다.
3. 평균 PSNR이 목표값을 처음 지나는 두 격자점 사이를 선형 보간한다.

3단계와 다른 점은 다음과 같다.
- 3단계에서는 선형 블러 길이를 고정(11, 21px)하고 궤적만 선형에 맞췄다. 이번에는 **선형과 궤적 모두** 같은 절대 목표값(28 / 26 / 24 / 22 / 20 dB)에 맞춘다.
- 선형 길이는 정수가 아닌 값도 쓴다. `linear_kernel`은 원래 실수 길이를 지원한다(끝점이 ±(L−1)/2).
- 격자를 넓히고 촘촘하게 했다.
  - 선형 L: 1–10px(0.25 간격), 10–30px(0.5), 30–120px(1)
  - 궤적 max_len: 2–40px(1), 40–100px(2), 100–200px(5), 200–600px(10)
  - 기존 궤적 격자(4–100px)의 끝인 100px에서 평균 PSNR이 21.0dB이라서, 20dB에 닿지 않았다.
- 보간한 크기로 보정용 200장에 다시 블러를 걸어 **실제 평균 PSNR**을 확인한다(`linear_calib_mean_psnr`, `traj_calib_mean_psnr`).
- 이미지별 무작위 값(선형 방향, 궤적 난수)은 3단계와 같은 시드를 쓴다. 그래서 같은 이미지는 다섯 단계와 기존 mid/strong 모두에서 방향과 궤적 모양이 같고 크기만 다르다.
- 출력
  - 보정: `experiments/data/calibration/calibration_5level.json`(곡선과 단계별 크기), `calib5_per_image.csv`
  - 평가 세트: `experiments/data/eval1000/{linear,traj}_{28,26,24,22,20}db/`
  - 메타데이터: `meta_5level.csv`(이미지별 파라미터와 PSNR), `summary_5level.csv`, `kernels_5level.npz`
- 실행 시간: 보정 4분 34초, 평가 세트 생성 42초(CPU 12개).

| 목표 | 선형 L (px) | 선형 PSNR 보정 / 평가 (dB) | 궤적 max_len (px) | 궤적 PSNR 보정 / 평가 (dB) | 커널 범위 평균 선형 / 궤적 (px) |
|---|---|---|---|---|---|
| 28 dB | 4.714 | 27.999 / 28.168 | 6.860 | 27.989 / 28.099 | 5.00 / 5.12 |
| 26 dB | 6.606 | 25.999 / 26.126 | 10.784 | 25.989 / 26.201 | 6.96 / 6.44 |
| 24 dB | 10.487 | 24.000 / 24.104 | 20.654 | 24.001 / 24.172 | 10.41 / 9.62 |
| 22 dB | 18.645 | 22.000 / 22.091 | 55.033 | 22.004 / 22.043 | 17.76 / 17.94 |
| 20 dB | 36.749 | 20.000 / 20.095 | 195.154 | 19.997 / 20.104 | 34.04 / 39.56 |

- "보정"은 보정용 200장, "평가"는 평가용 1000장의 평균(`summary_5level.csv`)이다.
- 커널 범위는 커널 값이 최댓값의 0.1% 이상인 영역의 가로·세로 중 큰 값이다. 궤적 커널의 최대 범위는 20dB 단계에서 157px이다.

- 보정 결과 사본(git 추적): `experiments/q1_data/calibration_5level.json`, `experiments/q1_data/summary_5level.csv`. `experiments/data/`는 git에서 제외되어 있어서 따로 복사했다.

### 사용자 결정 기록 (방향 전환 후)

- 질문 2의 "중간 강도" 블러는 **24dB 단계**(선형 L=10.487px, 궤적 max_len=20.654px)로 한다.
- 디스크 공간(남은 21GB) 때문에 평가에서는 복원 이미지를 모두 저장하지 않고 지표만 계산한다. 예시 그림용으로 **이미지 10장을 고정**해서, 모든 조건과 방법에서 같은 장면을 비교할 수 있게 한다.
- 궤적 20dB 단계는 커널이 매우 커서(최대 157px) **"극한 조건"으로 표시**한다. 결과표와 그래프에서 구분되게 하고, 단계별 커널 크기(평균/최대)를 결과표에 같이 남긴다.
- DeblurGAN v1은 **30분 안에 추론이 되지 않으면 멈추고 보고**한다.
- 커널을 안다고 가정한 고전 복원(Wiener 필터, Richardson-Lucy)을 "커널을 아는 경우의 비교 기준"으로 추가한다. v1이 되더라도 시간이 되면 추가한다.

### AI 활용 메모 (방향 전환)

- 사용자: 새 질문, 조건, 지표, 그래프 목록을 정했다(교수님 미팅 결과).
- AI: 기존 궤적 격자로는 20dB에 닿지 않는 것을 보정 결과에서 확인하고 격자를 넓혔다. 기존 데이터를 다시 만들지 않도록 새 단계를 따로 추가했다. 커밋에서 큰 재생성 가능 파일(탐지 JSON, TensorBoard 기록)을 빼는 것은 AI의 판단이다(디스크에는 남아 있음).
