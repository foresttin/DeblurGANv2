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

---

## 질문 1 준비: DeblurGAN v1 시도 (2026-12-14, 결과: 공식 가중치를 구할 수 없음)

사용자 지시: "30분 안에 추론이 안 되면 멈추고 보고". 약 10분 시도 후 멈췄다.

- 저장소: `https://github.com/KupynOrest/DeblurGAN`를 `/root/DeblurGANv1`에 복제했다(커밋 `2499a87`, 2019-12-25). 이 저장소 코드는 수정하지 않았다.
- 원저자가 올렸던 가중치 링크는 모두 사용할 수 없다.

  | 링크 (README와 그 이력) | 결과 |
  |---|---|
  | Google Drive `1liKzdjMRHZ-i5MWhC72EL7UZLNPj5_8Y` (현재 README) | 404 Not Found |
  | Dropbox `s/5r6cy0x72s8x9yf/latest_net_G.pth` (2018년 README) | Dropbox 오류 페이지 |
  | Dropbox 폴더 `sh/8oqo8eeq4zb75hw/…` (2018년 초 README) | 빈 폴더(118바이트 zip) |

  GitHub 이슈에도 2020년부터 같은 보고가 계속 있다(#188 "file is in owner's trash", #219, #225, #230, #234, #235). 원저자의 대체 링크는 없다.
- 저장소 안의 `checkpoints/experiment_name/latest_net_G.pth`(sha256 `9a5cd31d…`)는 **원저자가 아니라 기여자의 PR #134**(2019-03, 작성자 표시 "Unknown")로 들어온 체크포인트다.
  - 같이 들어온 `opt.txt`: `learn_residual: False`, 데이터 경로 `D:\Photos\TrainingData\BlurredSharp\combined`, 300 에폭 설정. `web/index.html`의 마지막 기록은 33 에폭이다.
  - 이 PR의 `ResnetBlock` 코드에는 연산자 우선순위 오류가 있다. `use_dropout=True`이면 블록마다 두 번째 합성곱이 빠진다. 체크포인트의 키는 이 (오류 있는) 구조와 정확히 일치한다(누락·초과 키 0개).
- 이 체크포인트로 평가 이미지 20장을 시험했다. 원래 테스트 코드처럼 train 모드에 dropout을 켰고, 이미지마다 시드를 고정했다. 640×428 이미지 한 장에 약 28ms 걸렸다.

  | 조건 | 블러 이미지 PSNR | v1, `learn_residual` 끔 (opt.txt) | v1, `learn_residual` 켬 (README) | v2-MobileNet |
  |---|---|---|---|---|
  | linear_24db | 24.30 | 11.02 | 23.50 | 26.15 |
  | traj_24db | 24.29 | 11.02 | 23.55 | 25.47 |
  | linear_20db | 20.14 | 11.03 | 19.92 | 21.54 |

  - `learn_residual`을 끄면 출력이 복원 영상이 아니라 잔차 지도(회색 바탕에 윤곽선)다. 그러니 실제로는 `learn_residual`을 켜고 학습된 체크포인트로 보이며, `opt.txt`와 맞지 않는다.
  - 켜면 출력이 블러 이미지와 거의 같고 PSNR은 블러 이미지보다 0.2~0.8dB 낮다. eval 모드에서도 비슷했다(linear_24db 23.06).
- 결론: 논문의 v1 가중치는 구할 수 없다. 저장소의 기여자 체크포인트는 추론은 되지만 디블러링 효과가 없다. 그래서 평가에 넣지 않고 사용자에게 보고했다. 대안으로 사용자가 지정한 고전 복원(Wiener, Richardson-Lucy)을 넣는다.
- **사용자 결정:** 저장소의 비공식(기여자) v1 체크포인트는 평가에 넣지 않는다.

---

## 질문 1·2 평가 준비 (2026-12-14)

### 새로 추가한 파일

- `scripts/degradations.py`: 테스트 조건 공용 함수.
  - `parse_condition()`: `linear_24db+sp3` 같은 조건 이름을 (블러 폴더, 노이즈)로 나눈다.
  - `add_noise()`: 블러 다음에 노이즈를 더한다(블러 → 센서 노이즈 순서). 결정적이다.
    - salt & pepper: 전체 픽셀 중 d%를 골라 절반은 검정(0,0,0), 절반은 흰색(255,255,255)으로 바꾼다. 세 채널이 함께 바뀐다.
    - Gaussian: 픽셀·채널마다 σ·z(z ~ N(0,1))를 더하고 반올림한 뒤 [0, 255]로 자른다. 잘림 때문에 실제 표준편차는 σ보다 약간 작다(한 이미지에서 σ 5/10/15 → 4.99/9.87/14.63).
    - 강도끼리 같은 난수를 쓴다. 1%에서 바뀐 픽셀은 3%, 5%에서도 바뀌고, σ 5/10/15는 같은 z에 배수만 다르다. 같은 이미지의 선형·궤적 블러에는 같은 노이즈가 들어간다. 강도 단계 사이의 비교에서 우연한 차이를 줄이려는 것이다.
    - 노이즈 이미지는 디스크에 저장하지 않고 평가할 때 만든다(디스크 절약).
  - `known_kernel()`: 평가 이미지를 만들 때 쓴 블러 커널을 시드로 다시 계산한다. 10개 조건 × 11장으로 다시 블러를 걸어 저장된 이미지와 110/110 일치함을 확인했다.
- `scripts/classic_deconv.py`: 커널을 아는 경우의 고전 복원(GPU, float32 FFT).
  - Wiener: X = conj(K)·Y / (|K|² + nsr).
  - Richardson-Lucy: 블러 이미지에서 시작해 반복한다.
  - 둘 다 커널 크기만큼 반사 패딩한 뒤 FFT로 계산하고 잘라낸다. 평가 블러도 반사 경계로 만들었다.
- `scripts/tune_classic.py`: Wiener의 nsr과 RL의 반복 횟수를 **보정용 200장**(평가 이미지와 겹치지 않음)에서 고른다. 10개 조건 평균 PSNR이 가장 높은 값 하나를 모든 조건에 쓴다.
  - 결과(`experiments/q1_data/classic_params.json`): **Wiener nsr = 0.005**(후보 0.001–0.05, 평균 29.10dB), **RL 100회**(후보 10–200, 평균 29.31dB, 150회는 29.31dB로 거의 같음).
- `experiments/q1_data/example_ids.json`: 예시 그림용 고정 10장. 규칙은 상자 3–12개, 가장 큰 상자 면적 > 96², 시드 0이다(후보 407장). ID: 7818, 20571, 38210, 92124, 158956, 181816, 297085, 375430, 475484, 482100.
- `scripts/run_q1.sh`: 질문 1 평가 실행(방법 5개 × 조건 10개).

### `scripts/evaluate.py` 수정

- `--method {none, v2, wiener, rl}`: 복원 방법. 기본값은 이전과 같다(`--model_tag none`이면 none, 아니면 v2).
- `--pre median3`: 복원 전에 3×3 median 필터(`cv2.medianBlur`)를 적용한다. 그 시간은 `deblur_e2e_ms`에 포함된다.
- 조건 이름에 노이즈(`+sp<d>`, `+g<s>`)가 있으면 블러 이미지를 읽은 뒤 노이즈를 더한다.
- `--save_ids`: 이 목록의 이미지만 복원 결과를 저장한다. 노이즈나 전처리가 있으면 `none`의 입력 이미지도 저장한다.
- SSIM을 저장된 파일 대신 메모리의 배열로 계산한다. 그래서 복원 이미지를 저장하지 않아도 SSIM이 나온다. PNG는 무손실이라 값은 같다.
- 이미지별 CSV에 `tp_c25`, `fp_c25`, `n_gt`(IoU 0.5, score ≥ 0.25)를 추가했다. COCOeval의 매칭에서 이미지별로 센 값이고, 합계가 전체 TP/FP/GT와 같다. 성공·실패 사례를 고를 때 쓴다.
- `results.csv`에 `method`, `pre`, `method_params` 열을 추가했다.
- **회귀 확인:** 수정 전후 스크립트로 같은 50장(linear_mid, none과 pretrained_mobilenet)을 평가해서, 이미지별 PSNR/SSIM/LPIPS/탐지 수와 전체 mAP·P/R·TP/FP가 모두 같음을 확인했다.

### 처리 시간 측정 조건

- 평가는 GPU를 혼자 쓰는 상태에서 돌린다. 튜닝이나 다른 시험과 겹친 측정은 결과에 쓰지 않는다.
- 100장 × 2조건으로 잰 이미지 한 장당 시간(중앙값, ms)은 아래와 같다. `deblur_e2e`는 전처리·후처리를 포함한다.

  | 방법 | linear_24db forward / e2e | traj_20db forward / e2e |
  |---|---|---|
  | v2-MobileNet | 7.96 / 14.58 | 8.02 / 14.86 |
  | v2-Inception | 30.11 / 36.81 | 29.62 / 36.12 |
  | Wiener (커널 앎) | 0.62 / 1.08 | 6.09 / 6.56 |
  | RL 100회 (커널 앎) | 21.16 / 21.64 | 26.69 / 27.14 |

  - Wiener와 RL은 커널이 클수록 패딩이 커져서 느려진다.
  - 커널을 만드는 시간은 포함하지 않았다. "커널을 이미 안다"는 가정이기 때문이다.

---

## 질문 1 평가 실행 (2026-12-14)

- `bash scripts/run_q1.sh`: 5개 방법 × 10개 조건 = 50행. 21:30:44에 시작해 22:40:28에 끝났다(약 70분). 오류는 없었다.

  | 방법 | 시간 |
  |---|---|
  | none | 10.5분 |
  | v2_mobilenet | 14.0분 |
  | v2_inception | 17.5분 |
  | wiener_known | 12.3분 |
  | rl_known | 15.5분 |

- 평가하는 동안 GPU를 쓰는 다른 작업은 돌리지 않았다(표·그래프 스크립트는 CPU만 사용).
- 표와 그래프: `python scripts/summarize_q12.py` → `experiments/eval/summary_q12/`.
- **선명 원본(none/sharp) 재평가:** 예시 그림에 선명 원본의 이미지별 TP를 쓰려고, 새 `evaluate.py`로 다시 돌렸다. 재평가 전의 이미지별 CSV와 결과 행은 `experiments/eval/logs/none__sharp_*_before_rerun.csv`에 백업했다. 비교 결과 mAP·P/R·TP/FP 등 11개 값과 이미지별 탐지 수가 모두 같았고, 이미지별 `tp_c25`, `fp_c25`, `n_gt` 열만 새로 생겼다.
- 질문 2 평가(`bash scripts/run_q2.sh` + Inception 두 방법)는 질문 1이 끝난 직후(22:41) 자동으로 이어서 시작했다.

---

## 질문 2 평가 실행과 결과 문서 생성 (2026-12-14 ~ 12-15)

- `bash scripts/run_q2.sh none v2_mobilenet median3_v2_mobilenet v2_inception median3_v2_inception`
  - 22:41:17에 시작해 00:24:39에 끝났다(약 103분). `q2_*.log`에 Traceback은 없었다.
  - 결과는 노이즈 12개 조건 × 5개 방법 = 60행, 그리고 median 두 방법의 노이즈 없음 24dB 2조건 = 4행이다. `none`, `v2_*`의 노이즈 없음 행은 질문 1의 행을 그대로 쓴다.

  | 방법 | 시간 |
  |---|---|
  | none | 14.7분 |
  | v2_mobilenet | 18.1분 |
  | median3_v2_mobilenet | 21.4분 |
  | v2_inception | 22.7분 |
  | median3_v2_inception | 26.5분 |

- 실행 중에는 GPU를 쓰는 다른 작업을 하지 않았다.

### 그림 스크립트 수정 (그림을 직접 열어 보고 고침)

- `scripts/summarize_q12.py`
  - median 두 방법의 표식을 각각 `P`(+)와 `X`(×)로 바꿨다. 산점도에서 median 없는 같은 모델과 색·모양이 같아 구분되지 않았기 때문이다.
  - 얇은 표식(+, ×)은 흰 테두리에 묻혀서, 테두리를 계열 색으로 칠했다.
  - 산점도 범례가 양옆으로 잘려서 4열 2줄로 바꿨다.
  - 상관계수 글자가 점과 겹쳐서 패널 제목 둘째 줄로 옮겼다.
- `scripts/plot_examples_q12.py` (A 성공/실패 그림)
  - 세로 사진과 가로 사진이 섞이면 둘째 줄 제목이 첫 줄 이미지 위에 겹쳤다. 모든 칸을 같은 정사각형에 흰 여백으로 맞추고, `tight_layout` 대신 여백을 직접 지정했다.
  - 질문 2의 노이즈 조건에서는 v2-MobileNet 단독의 ΔTP가 고정 10장 모두 0이었다. 그런데도 "success/failure"로 표시돼 있었다. 이제 ΔTP > 0일 때만 success, ΔTP < 0일 때만 failure로 표시하고, 0이면 "largest/smallest ΔTP (no TP gain/loss)"로 표시한다.
  - 기준 방법(v2-MobileNet 대비 복원 없음)은 결과를 보기 전에 정한 대로 유지했다.

### 관찰 사실 자동 생성 (`scripts/write_observations_q12.py`, 새 파일)

- `experiments/eval/summary_q12/observations.md`를 만든다. `make_results_md.py`가 이 파일을 RESULTS.md 5절에 그대로 넣는다.
- 문장 속 숫자는 전부 `results.csv`와 `scatter_corr.csv`에서 계산한다. 사람이 정한 것은 어떤 비교를 적을지뿐이다.
- 문장은 "N/M개 조건", "최소~최대" 형태로 썼다. 그래서 재평가로 숫자가 바뀌어도 문장이 거짓이 되지 않는다.
- 해석(원인, 이유)은 적지 않았다.
- 검산: 5절의 숫자 150개 중 144개는 1~3절 표에 같은 값이 있다. 나머지 6개는 차이 값이고 표에서 손으로 다시 계산해 맞음을 확인했다.
  - PSNR 차이: +0.01, +0.28, +4.10, +7.66 dB.
  - mAP 차이: −0.0031, −0.0086.
- mAP 차이의 통계적 불확실성(부트스트랩 신뢰구간)은 계산하지 않았다. 이 점을 5절에 적었다.

### `scripts/make_results_md.py` 수정

- 머리말: "관찰한 사실 절만 손으로 썼다" → 관찰 사실도 스크립트가 숫자를 계산해 만든다고 고쳤다.
- 2-6절(질문 2 처리 시간)을 추가했다. median 필터 시간은 e2e에만 들어간다.
- 3절 "PSNR 최고 vs mAP 최고" 표
  - 조건과 방법을 내부 태그 대신 다른 표와 같은 한국어 이름으로 표시한다.
  - 후보를 질문별로 나눴다. 질문 1 조건은 질문 1의 복원 방법 4개, 노이즈 조건은 질문 2의 처리 방법 4개다. 이전에는 질문 1의 24dB 조건에 median 방법도 후보로 들어갔다. 결과는 같았다.
- 그림 목록의 성공/실패 설명에 ΔTP 0 표시 규칙을 추가했다.

### AI 활용 메모 (질문 2 마무리)

- 그래프와 예시 그림은 생성 후 AI가 이미지를 직접 열어 확인했다. 범례 잘림, 표식 구분 불가, 글자 겹침, ΔTP 0인데 "success"로 표시된 문제를 찾아 고쳤다.
- RESULTS.md를 처음부터 끝까지 읽고 다음 두 문제를 찾아 고쳤다.
  - 3절 표에서 질문 1의 24dB 행이 "노이즈 없음"으로 잘못 표시됨(라벨 덮어쓰기 순서 오류).
  - 질문 2 처리 시간 표가 없음.

---

## 쉬운 설명 페이지 (2026-12-20)

사용자 요청: 지금까지 한 일을 모르는 사람에게 쉽게 설명할 수 있게 정리하고, 이를 HTML로(주제, 개요, 실험 결과까지) 만들기.

### 새로 추가한 파일 (`docs/explainer/`)

- `build.py`: 페이지가 읽는 데이터와 예시 이미지를 만든다.
  - `data.js`: `results.csv`, `summary_q12/*.csv`, 예시 사진의 이미지별 CSV에서 숫자를 읽어 만든다. 막대, 표, 산점도는 모두 이 파일을 읽어 그린다.
  - `img/*.jpg` 121장: 고정 예시 10장 중 158956번 사진에서 가장 큰 물체 주변 256px을 잘라 조건 × 방법별로 저장했다.
  - `project_summary.html`: `index.html`에 데이터와 이미지를 모두 넣은 단일 파일(약 2.5 MB)이다. 파일 하나로 열거나 보낼 수 있다.
- `index.html`: 설명 페이지. 구성은 다음과 같다.
  - 결론 3가지
  - 흔들림 세기·종류를 바꿔 보는 예시 화면
  - 용어, 실험 방법
  - 질문 1·2 결과
  - 지표를 바꿔 보는 전체 결과 표
  - 화질과 탐지의 관계(산점도)
  - 지금까지 한 일, 주의할 점, AI 활용
- 본문 문장 속 숫자는 RESULTS.md의 표에서 옮겨 적고 손으로 대조했다.
- 이 환경에는 브라우저가 없어서 화면 렌더링은 직접 확인하지 못했다. 스크립트와 데이터 키는 읽어서 점검했다.

### 정정

- 질문 2 완료 보고에서 "median 필터를 넣으면 한 장당 약 0.5~0.8 ms 늘어난다"고 했다. 다시 계산해 보니 정확한 값은 다르다. 페이지에는 아래 값을 썼다.
  - 조건 14개의 평균 증가: MobileNet 0.65 ms, Inception 0.37 ms.
  - 조건별 증가: MobileNet +0.14~+1.35 ms, Inception −0.47~+1.26 ms.

---

## 질문 3(RQ3): 객체 종횡비 × 블러 방향 (2026-12-20)

사용자 요청: 객체의 종횡비(AR)와 모션 블러 방향의 관계가 탐지·디블러링에 주는 영향을 새 연구 질문으로 추가해 실제로 실험하고, EDA부터 통계, 그림, 문서까지 끝내기. 재학습 금지, 가중치 변경 금지, 질문 1·2 결과 보존. 결과 문서는 `experiments/rq3/RQ3_RESULTS.md`.

### 수정한 기존 코드 (수정 전 사본: 세션 scratchpad `evaluate_before_rq3.py`, `degradations_before_rq3.py`, `evaluate_before_rot.py`)

- `scripts/degradations.py`
  - 새 조건 이름 `dir_a<각도>_l<길이>`(예: `dir_a090_l21`)를 추가했다. 선명 원본에 선형 커널 하나를 즉시 적용한다.
    - 새 함수: `parse_direction`, `direction_kernel`(커널 캐시), `apply_condition`.
  - 이 조건에서 `source_dir`는 `sharp` 폴더를, `parse_condition`은 노이즈 없음을 돌려준다.
  - 기존 조건에서는 `apply_condition`이 입력을 그대로 돌려주므로 질문 1·2 동작은 그대로다(회귀 검사로 확인, 아래).
- `scripts/evaluate.py`
  - 입력 이미지에 `apply_condition`을 거친다. 웜업 이미지도 같다.
  - `--g_eval_mode`: 설계 검토용이며 기본값은 꺼짐이다. DeblurGAN 생성기를 eval 모드로 돌려 원래 방식(train-mode BN)과 비교하려고 넣었다.
  - `--rot_restore 90`: 사후 진단용이며 기본값은 0이다. DeblurGAN 입력을 90° 돌렸다가 출력을 되돌린다.
  - results.csv에 `g_mode`, `rot_restore` 열을 추가했다(새 run에만 기록된다).
  - `upsert_results`에 파일 잠금(fcntl)과 임시 파일 교체를 넣었다. 세 방법을 동시에 돌릴 때 results.csv 행이 사라지지 않게 하려는 것이다.

### 새 스크립트 (`scripts/`)

- 공통 정의: `rq3_common.py`
  - 경로, 각도 정의(이미지 좌표, x 오른쪽, y 아래, 0° 수평, 45° "\", 90° 수직, 135° "/")
  - AR·크기 그룹, RBL, 객체 매칭
- STEP 1·2:
  - `rq3_eda.py`: 객체 표, 그룹·클래스·크기 분포, 형태 반전 후보, 대표 이미지
  - `rq3_kernels.py`: 커널 12개 생성과 검증
- STEP 3 실행:
  - `run_rq3.py`: 36개 run. 이어서 실행할 수 있고, 우선순위는 21px 0/90 → 21px 45/135 → 11/31px이다. 명령과 시간을 기록한다.
  - `experiments/rq3/smoke/run_smoke.sh`: 50장 smoke test와 GPU 메모리 기록
- STEP 4~8 분석:
  - `rq3_object_level.py`: 객체 × 조건 표, 전이 분류, TP 일치 검사
  - `rq3_metrics.py`: 그룹 recall, ΔR, G, 격차 감소, 회복률, 전이 확률. 모두 이미지 단위 클러스터 부트스트랩 CI를 붙인다.
  - `rq3_stats.py`: 사전 고정 주 검정 4개와 Holm 보정, 대비, cluster-robust GLM, RBL 로지스틱 모형(GroupKFold), 실패율 구간, 신뢰도
  - `rq3_flip.py`: 같은 클래스의 세로형 vs 가로형 비교(log2 면적 1:1 매칭)
- 사후 진단과 검사:
  - `rq3_rot_diag.py`: 회전 복원 진단(결과를 본 뒤 추가)
  - `rq3_regression_check.py`: 수정한 evaluate.py로 질문 1·2 조건을 다시 돌려 기존 결과와 비교
- STEP 9 그림:
  - `rq3_figures.py`: Fig 1~7과 보조 그림
  - `rq3_examples.py`: 정성 비교 이미지. 사례는 규칙과 고정 시드로 고르고, 다시 만든 이미지의 PSNR을 대조한다.
- STEP 7 AI 데이터 준비 (이미지는 아직 없다):
  - `rq3_ai_candidates.py`: 후보 선정, 프롬프트, 폴더, 템플릿
  - `rq3_ai_annotate.py`: GT 박스 그리기와 검사
  - `rq3_ai_run.py`: 같은 실험을 AI 이미지에 돌린다. 원본으로 돌리는 파이프라인 시험 모드가 있다.
- STEP 10 문서:
  - `rq3_config.py`: 실험 설정을 `config.json`으로 저장
  - `make_rq3_results_md.py`, `make_rq3_results_md_rest.py`: RQ3_RESULTS.md 생성
  - `rq3_numcheck.py`: 문서 수치 자동 검산
  - `run_rq3_analysis.sh`: 분석 전체 실행과 단계별 시간 기록

### 설계 결정과 이유

- **결과 폴더 위치.** 요청 예시는 `results/rq3/`였지만, 기존 구조(`experiments/`)에 맞춰 `experiments/rq3/`에 두었다.
- **선명 원본 결과는 재사용.** 질문 1의 선명 원본 run(`experiments/eval/detections/none__sharp.json`)을 그대로 썼다. YOLO 설정이 같다.
- **블러 세기와 경계 처리.**
  - 블러는 물리적 길이를 고정했다(PSNR 보정 없음, 요청대로).
  - 원본 해상도에서 적용하고, 경계는 reflect로 처리했다. JPEG·노이즈·리사이즈는 없다.
- **DeblurGAN-v2는 원래 방식(train-mode BN)을 유지했다.**
  - 50장 smoke test에서 eval 모드는 복원 효과가 거의 사라졌다(MobileNet PSNR 22.95 vs train 25.08, 복원 없음 22.70).
  - 그래서 질문 1·2와 같은 방식을 유지했다. 가중치는 바뀌지 않는다.
- **대각선 커널 해석.**
  - 대각선 커널은 서브픽셀 보간 때문에 수직 방향으로 0.41 px 정도 더 퍼진다.
  - 그래서 축 방향과 대각선은 직접 비교하지 않고, 45° vs 135°를 대조군으로만 쓴다.
- **분석 기준.**
  - 주 지표는 같은 객체의 0° vs 90° 쌍 비교(ΔR)다. 크기·클래스가 형태와 강하게 얽혀 있기 때문이다(Cramér's V 0.38).
  - 주 검정 4개는 21px 90° 결과를 보기 전에 `rq3_stats.py`에 고정했다.
- **동시 실행과 처리 시간.**
  - 세 방법을 GPU 하나에서 동시에 실행했다. 합계 약 3 GB였고, 순차 실행이면 약 50분 걸린다.
  - 그래서 RQ3의 처리 시간은 질문 2와 비교할 수 없다.
- **회전 진단은 사후 실험.**
  - 복원 후 90° 결과가 크게 나쁜 것을 본 뒤에 추가했다.
  - 원인을 좁히는 용도로만 쓰고, 가설 검정에는 넣지 않았다.

### 패키지

- `uv pip install pandas scikit-learn statsmodels`로 설치했다. 의존성으로 patsy, formulaic, narwhals, pytz, threadpoolctl 등이 함께 설치됐다.
- 설치 전 dry run으로 numpy 2.2.6, torch 2.14.1+cu132가 바뀌지 않음을 확인했다.
- pyarrow는 설치하지 않았다. 그래서 객체 단위 원자료는 Parquet가 아닌 CSV로 저장했다.

### 문서 생성기·검산기 수정 (결과 문서를 읽고 고침)

- `rq3_numcheck.py`
  - 판정처럼 문서에 한국어로 바뀌어 들어가는 값을 위해 `mapping` 인자를 추가했다. 원래 값과 변환표를 함께 저장하고, 검산할 때 같은 변환을 다시 적용한다.
    - 처음에는 판정 원문(`consistent` 등)을 문서에서 찾다가 44건이 "문서에 없음"으로 실패했다.
  - `getkv`를 추가했다. smoke test 시간(`smoke/wall_seconds.txt`)도 출처를 기록하게 했다. 처음에는 손으로 옮긴 값으로 잡혀 3건이 실패했다.
  - p값 형식 `p3`을 추가했다. 0.001 미만이면 `< 0.001`로 적는다. 처음에는 "Holm p = 0.000"으로 나왔다.
- `make_rq3_results_md.py`, `make_rq3_results_md_rest.py`
  - 표 셀의 `|`를 이스케이프했다. `|I|`가 표 칸을 깨뜨렸다.
  - 회복률 칸에 `(nan)`이 찍히던 것을 고쳤다. 분모 플래그는 한국어로 표시한다.
  - 모형 비교 표의 "더 좋은 모형" 칸을 내부 이름 대신 한국어 짧은 이름으로 바꿨다.
  - H5 판정을 둘로 나눴다. 원문(상대 길이 vs 절대 길이)은 탐색적 비교로 "일치"다. 사전 주 검정 P4(방향 성분)는 "반대"다. 이전에는 "반대" 하나만 적혀 있었다. 주 검정 결과는 그대로 두고 표기만 정확하게 했다.
  - 서술을 데이터에 맞게 고쳤다.
    - 10-1절: "Fig 4의 곡선을 평행 이동"은 로그 오즈 척도에서만 맞는다. pp 척도에서는 기울기도 커진다는 설명을 추가했다.
    - 10-3절: 크기 층별 I 판정 개수를 데이터에서 직접 세어 넣었다(27칸 중 일치 23, 보류 4, 반대 0).
    - 10-4절: Fig 6 해석을 그림 모양에 맞게 고쳤다. 같은 RBL에서 축 방향 블러가 더 많이 실패한다.
    - 10-5절: 형태와 무관한 방향 요인은 I에서는 상쇄된다. 하지만 세로형 단독 ΔR(−1.3 pp)은 그 범위 안이라 단독으로 주장하지 않는다는 내용을 추가했다.
    - "복원 후 격차 10 pp 이상"을 실제 값(+8.8 pp)으로 고쳤다.
    - Q&A의 "복원 후 PSNR과 mAP의 방향 순서가 다르다"는 사실과 달라서 고쳤다. 순서는 비슷하고, 크기가 다르다.
    - "질문 1·2 결과 재현"을 실제로 한 범위인 "질문 1 조건 일부"로 고쳤다.
    - 쌍 개수 범위(10~58)를 데이터에서 가져오게 했다.
    - 대표 이미지 서술에 표본 크기를 넣었다(가로형 사람 6개 중 누운 사람 1개).

### 검증 결과 (2026-12-20)

| 검사 | 결과 | 파일 |
|---|---|---|
| 블러 커널 12개(합, 중심, 각도, 길이, 델타·선 영상) | 모두 통과 | `experiments/rq3/kernels/kernel_check.csv` |
| 객체 매칭 합계 == results.csv TP == per_image TP | 36/36 run 일치, 선명 3740/7574 == 질문 1 | `experiments/rq3/object_level/consistency_check.csv` |
| 정성 이미지 재생성 PSNR(0.01 dB 이내) | 54/54 | `experiments/rq3/examples/regeneration_check.csv` |
| AI 데이터 실행 스크립트 파이프라인 시험 | 1134/1134행, 선명 189/189 일치 | `experiments/rq3/ai_images/pipeline_test/pipeline_check.json` |
| 회귀 검사: 수정한 evaluate.py로 질문 1 조건(linear_24db, traj_24db+g10) × (none, v2_mobilenet), 20장 | PSNR/SSIM/LPIPS 차이 0, 탐지 결과 완전히 동일, ALL OK | `experiments/rq3/regression_check.json` |
| 회전 진단: TP 합계 대조 | 통과 | `experiments/rq3/diagnostic_rot90/rot_diag_summary.csv` |
| 문서 수치 자동 검산 | 1253개 재계산 일치, 출처 없는 소수 0개 | `experiments/rq3/RQ3_numbers.json` |
| BN 모드(train vs eval) smoke test | train 유지 근거 | `experiments/rq3/smoke/results.csv` |

- 본 실험 시간: none 1679 s, MobileNet 1983 s, Inception 2238 s(세 프로세스 동시 실행, 약 37분).
- 회전 진단(사후): 입력을 90° 돌려 복원하면 ΔR 부호가 뒤집혔다. MobileNet은 +8.8 → −8.0 pp, Inception은 +3.9 → −3.5 pp였다. 복원 모델의 방향 편향으로 해석했다.
- 분석 체인 재실행(`bash scripts/run_rq3_analysis.sh`)
  - 첫 실행은 마지막 검산 단계에서 실패했다. 부록의 분석 단계 시간 3개가 출처 없이 문서에 들어갔기 때문이다. 시간도 `analysis_times.csv`에서 등록해 읽도록 고친 뒤 다시 돌렸고, 모든 단계가 exit 0으로 끝났다.
  - 총 약 170 s가 걸렸다. 통계 56 s, AI 파이프라인 시험 47 s가 대부분이다.
  - 문서 수치 1262개가 재계산 결과와 일치했다.
- 재현성
  - 처음부터 다시 돌린 뒤의 `metrics/*.csv`, `statistics/*.csv` 17개를 직전 결과와 비교했다. 모두 바이트 단위로 같았다.
  - 범위: 객체 매칭은 탐지 파일이 바뀌지 않으면 캐시(`object_level/per_run/`)를 다시 쓴다. 그래서 이 비교는 매칭 이후 단계(지표·통계·그림·문서)의 재현이다. 매칭 합계와 TP의 일치 검사는 매번 다시 실행된다.
- `rq3_ai_candidates.py` 설명문: AR ≤ 1.25 버스를 "front view"라고만 적었지만 실제로는 3/4 시점(예: 202339)도 들어 있다. 그래서 "front or 3/4 view, chosen by box shape only"로 고쳤다. 후보 선정 결과는 같다.

## 발표 자료 폴더 (2026-12-21)

- `scripts/build_presentation_assets.py`(새 파일): `presentation_assets/`를 처음부터 다시 만든다.
  - 기존 파일은 `shutil.copy2`로 복사만 하고, 원본은 바꾸지 않는다.
  - RQ1·RQ2 그래프는 `scripts/summarize_q12.py`를 임시 폴더에서 다시 실행해 300 dpi PNG와 SVG로 새로 저장한다. 이때 다시 계산한 표 3개(q1_table, q2_table, scatter_corr)가 원본 CSV와 같은지 확인한다.
  - 매니페스트(`MANIFEST.csv`)에는 복사한 파일마다 원본과 바이트 단위로 같은지 기록한다.
  - 마지막에 `presentation_assets.zip`을 만들고 testzip으로 검사한다.
  - RQ4는 `experiments/rq4/RQ4_RESULTS.md`와 `experiments/rq4/STATUS_COMPLETE`가 모두 있을 때만 "완료"로 표시하고 결과를 복사한다.
- `scripts/readme_presentation.py`(새 파일): 발표 자료 README(한국어) 본문을 만든다.
- 제외한 것: 데이터셋, 체크포인트, 탐지 JSON, 대량의 복원 이미지, 폐기한 v1 모델로 만든 그림.

## 질문 4(RQ4): 회전 기반 추론 전략 (2026-12-21)

계획서 `experiments/rq4/RQ4_EXPERIMENT_PLAN.md`는 GPU 결과를 보기 전에 작성했다. SHA-256은 `plan_lock.json`에 있다. 실행 중 생긴 사실과 계획서가 정하지 않은 세부 규칙은 `experiments/rq4/RQ4_RUN_NOTES.md`에 적었다. 세부 규칙도 결과를 보기 전에 적었다.

### 수정한 기존 코드 (수정 전 사본: `experiments/rq4/backup_before_rq4/`)

- `scripts/evaluate.py`
  - `Deblurrer`에 RQ4 파이프라인을 추가했다: `g_float`, `g_rot`, `to_uint8`, `pipeline`, `PIPELINES`.
    - standard = G(x), rot90 = R⁻¹GR(x), tta = ½G(x) + ½R⁻¹GR(x), double = G(G(x)), seq = R⁻¹GR(G(x)), revseq = G(R⁻¹GR(x)).
    - 첫 입력은 `Predictor._preprocess`와 같다(정규화, 32 배수 0 패딩, `_array_to_batch`). 두 번째 입력은 첫 출력의 float32 값을 그대로 쓴다(재정규화·양자화 없음). uint8 변환은 마지막에 `_postprocess`와 같은 식으로 한 번만 한다.
  - `--pipeline` 인자를 추가했다. 기본값 ''이면 RQ1~3과 같은 기존 경로를 탄다. `--rot_restore`, `--g_eval_mode`와는 함께 쓸 수 없다.
  - results.csv에 `pipeline`, `n_gen_passes`, `data` 열을 추가했다. 기존 열은 그대로다.
  - `Deblurrer.trace`를 추가했다. smoke test에서 생성기 입출력을 기록하는 용도이고, 기본값은 꺼져 있다.
- `scripts/degradations.py`
  - 복합 방향 블러 조건 `cdir_a<각1>+<각2>_l<길이1>+<길이2>`를 추가했다(`parse_compound`, `apply_compound`).
    - float32 이미지에 커널 두 개를 차례로 합성곱한다(reflect 경계, RQ3와 같은 `linear_kernel`). 반올림·clip은 마지막에 한 번만 한다.
  - 기존 조건의 처리는 바뀌지 않았다. smoke test에서 블러만 넣은 0번 run 5개가 RQ1·RQ3와 바이트 단위로 같음을 확인했다.

### 새 스크립트 (`scripts/`)

| 파일 | 역할 |
|---|---|
| `rq4_prepare_data.py` | holdout 791장(평가·미세조정·보정 어디에도 안 쓴 val2017 이미지 전부) PNG와 주석, ID 중복 검사 |
| `rq4_calibrate_compound.py` | calib 200장에서 복합 블러 단계 길이를 단일 21 px 평균 PSNR에 맞춤(이분 탐색), 순서 교환 확인 |
| `rq4_smoke.py` | 구현 검증 16항목 중 실행 전 항목, RQ1·RQ3 결과 재현(100장), 처리량 측정 |
| `run_rq4.py` | 동시 실행·이어서 실행 가능한 실행기(계획서 순서 T1~T6), 재사용 목록 `reuse_map.csv`, GPU 로그 |
| `rq4_common.py` | 공통 정의(방법 A~F, 태그, 데이터셋, 재사용 run 경로 찾기) |
| `rq4_object_level.py` | GT별 탐지 여부 행렬, TP 합계·ID 검사(검증 13, 14) |
| `rq4_analysis.py` | 방향 지표, 부트스트랩 CI, 주 검정 P1~P5, holdout 반복, H4/H6/H7, 5분류, 전이, 형태·크기별 분석 |
| `rq4_latency.py` | 추론 비용(CUDA event, 파이프라인, YOLO 포함 e2e, P95, 최대 메모리), 방법마다 새 프로세스 |
| `rq4_figures.py` | 그림 1~11, 보조 그림 S1~S3(PNG 300 dpi + SVG, CSV에서 수치) |
| `rq4_examples.py` | 정성 사례 7유형(규칙 + 시드 0 무작위), 재생성 PSNR 검사 |
| `rq4_numcheck.py` | `rq3_numcheck.py` 사본(경로만 RQ4) |

### 설계 결정과 이유

- RQ3 결과 재사용: 새 코드 경로로 100장을 다시 돌려 이미지별 지표와 탐지 결과가 기존과 완전히 같을 때만 재사용했다(21/21 일치). 재사용한 run은 복사하지 않고 `experiments/rq4/predictions/reuse_map.csv`에서 원래 파일을 가리킨다. 디스크를 아끼고, 원본 결과는 건드리지 않기 위해서다.
- 동시 실행 10개(`--workers 10`, 프로세스당 SSIM 작업자 2개, `OMP_NUM_THREADS=2`): smoke 처리량을 보고 정했다. 정확도 run의 시간 값은 동시 실행 상태라 추론 비용 분석에 쓰지 않는다. 비용은 `rq4_latency.py`가 GPU를 단독으로 쓰는 상태에서 따로 잰다.
- 복원 이미지는 저장하지 않는다(`--no_save_restored`). 정성 사례 이미지만 같은 코드로 다시 만든다.

### 분석·문서 단계 (2026-12-21)

| 파일 | 역할 |
|---|---|
| `make_rq4_results_md.py` | `RQ4_RESULTS.md`(26절, 한국어) 생성. 모든 소수는 `Numbers`로 CSV에서 읽고 출처를 `RQ4_numbers.json`에 기록. 결과에 기대는 문장은 `claim()`으로 데이터 조건을 확인해서, 조건이 깨지면 문서 생성이 실패한다 |
| `run_rq4_analysis.sh` | 분석 순서: 객체 매칭 → 처리 시간(GPU 단독) → 통계 → 그림 → 정성 사례 → 문서 → 수치 검사. 단계별 시간을 `experiments/rq4/analysis_times.csv`에 기록 |

- `rq4_numcheck.py`: 문서와 비교하기 전에 표 칸의 `\|`를 `|`로 되돌리도록 고쳤다. 표 안의 `|ΔR|` 같은 통계량 이름이 "문서에 없음"으로 잘못 잡혔기 때문이다.
- `rq4_analysis.py`: 아직 끝나지 않은 실험이 있을 때도 돌 수 있게 했다(빈 결과에서 마지막 출력 생략). `direction_metrics.csv`에 4방향 평균 PSNR·SSIM·LPIPS·precision을 추가했고, `cost_benefit.csv`(처리 시간 측정 뒤)와 `run_times.csv`를 만든다.
- `rq4_figures.py` 배치 수정(그림을 직접 보고 고침):
  - 그림 1: 방법 이름이 색 막대·상자와 겹쳐서 위치를 옮겼다.
  - 그림 4: 라벨이 서로 겹치고, 블러만(0)이 y축을 눌러서 0을 그림 밖 주석으로 옮기고 라벨을 오른쪽에 세로로 정렬했다(가는 연결선). y축이 0에서 시작하지 않는다고 제목에 적었다.
  - 그림 5: 값이 비슷한 평균·최악 라벨이 겹쳐서 평균은 점 왼쪽, 최악은 오른쪽에 두었다. 오른쪽 끝 라벨이 잘려서 x 범위를 넓혔다.
  - 그림 11: 막대 위 증가·감소 숫자가 서로 겹쳐서, 막대 오른쪽 한 줄 요약("+a gained, −b lost → net")으로 옮겼다. 왼쪽 x축 제목이 잘려서 줄였다.
  - 그림 6: 길이별 평균 recall이 방법끼리 거의 겹쳐서 차이가 보이지 않았다. 윗줄을 "평균 recall − A"로 바꾸고(A는 0 기준선), 아랫줄은 \|ΔR\|로 두었다. CI 음영은 A와 C에만 그려 겹침을 줄였다. 오른쪽 끝 라벨은 그림 4와 같은 방식으로 세로 정렬했다. 블러만(0)은 축 밖 주석으로 옮겼다.
  - 그림 8: 범례가 왼쪽 패널 안에 있어서 패널 사이가 크게 벌어졌다. 범례를 그림 아래 한 줄로 옮겼다.
- `make_rq4_results_md.py` 해석 추가(모든 정성 문장은 `claim()`으로 데이터와 맞는지 확인하고, 숫자는 `rq4_numcheck.py`가 다시 계산해 대조한다):
  - 10-3절(블러 길이별), 15절(선명 원본·H6), 16절(H7), 23절 결론 7번, 24절(발표용 요약), 25절 예상 질문 6개 추가(총 23개).
  - 16절 표의 조건 이름이 `dir_a045_l21` 같은 내부 이름으로 나와서 "단일 45°" / "복합 0° + 45°"로 바꿨다. 조건 묶음 이름 매핑(`H7_FAM`)이 실제 CSV 값과 달라 그대로 나오던 것도 고쳤다.
  - 15절 선명 원본 recall이 없는 열 이름(`recall_c025`)을 읽고 있어서 `recall`로 고쳤다(선명 원본 실험이 끝나 이 절이 처음 만들어질 때 드러남).
  - GPU 실험 종료(05:18) 뒤 추가: 11-3절(같은 길이 복합 블러), 17절 해석(처리 시간), 20절 해석(정성 사례), 23절 결론 9·10번, 25절 처리 시간 질문(총 24개). 11절의 PSNR 맞춤 해석이 같은 길이 표 뒤에 나오던 순서를 11-2절 바로 뒤로 옮겼다.
  - 7절 환경 표의 버전 문자열(CUDA 13.2 등)이 `rq4_numcheck.py`에서 "출처 없는 소수"로 잡혀서 코드 표기(백틱)로 바꿨다. 버전은 결과 수치가 아니기 때문이다.
- 그림 10(성능 vs 처리 시간): 방법 라벨이 서로 겹쳤고, 블러만(0) 기준선 때문에 y축이 넓어져 방법 간 차이가 보이지 않았다. 블러만은 패널 제목의 축 밖 표시로 옮기고, y축을 방법 범위로 좁히고(제목에 "y축이 0에서 시작하지 않음" 표기), 라벨을 오른쪽에 세로 정렬했다(그림 4와 같은 방식).
- `run_rq4_analysis.sh`: `SKIP_LATENCY=1`로 다시 돌릴 때 이전 처리 시간 측정 기록(`analysis_times.csv`의 해당 행)을 지우지 않고 유지한다. 처리 시간은 GPU 실험이 끝난 직후 한 번만 쟀고 다시 재지 않았다.
- 최종 분석 실행: 05:19 전체 실행(처리 시간 포함, 수치 검사에서 버전 문자열 2건 때문에 실패) → 위 수정 → `SKIP_LATENCY=1`로 다시 실행해 모든 단계 exit 0, 수치 검사 문제 0건. 객체 매칭 일치 검사 310/310 run(새 실행 265 + 재사용 45).

## 실제 사진 검증 실험 (2026-12-21)

합성 실험의 발견("DeblurGAN-v2는 수평 블러를 수직 블러보다 잘 복원하고, 입력을 90° 돌리면 반대가 된다")이 실제 사진에서도 보이는지 확인한다. 학습 없이 추론만 한다.

- 새 스크립트 `scripts/realdata_eval.py`
  - 입력: `realdata/A_train__*.jpg`(기차가 수평으로 지나간 실제 모션 블러 7장), `realdata/E_sharp__*.jpg`(선명 대조군 7장).
  - 주 분석 4장(DSC04038, DSC04056, DSC04127, DSC04128)은 결과를 보기 전에 사용자가 정했다. 보조 3장은 DSC04052, DSC04081, DSC04122다.
  - 전처리: EXIF 방향 정보를 먼저 적용해 사진을 똑바로 세운다. 카메라 JPG는 픽셀을 돌린 채 저장하고 회전 정보만 붙이는 경우가 있어서, 무시하면 수평 블러가 수직이 될 수 있다. 그다음 긴 변을 640 px(주) / 1280 px(보조)로 줄인다(`cv2.INTER_AREA`, 확대는 하지 않음). 줄인 입력은 PNG로 저장한다.
  - 조건(백본 2개 각각):
    - 복원 없음
    - 그대로 복원 G(x)
    - 90° 회전 복원 R⁻¹G(Rx)
    - TTA (G(x) + R⁻¹G(Rx)) / 2
    - 복원은 RQ4와 같은 `Deblurrer.pipeline` 코드를 쓴다. TTA 평균은 8비트로 바꾸기 전의 실수 값에서 한 번 한다.
  - YOLO11n은 항상 원래 방향 이미지에 돌린다. conf 0.25, NMS IoU 0.7, imgsz 640으로 프로젝트 전체와 같다. 1280 px 입력도 YOLO 쪽은 imgsz 640이다(탐지기 설정을 바꾸지 않기 위해).
  - 출력(`experiments/realdata/`):
    - 사진별 표 `per_image.csv`: train 탐지 여부·최고 신뢰도, person 탐지 여부·신뢰도, 전체 탐지 수
    - 요약 `summary_blur.csv`: 주 4장 / 전체 7장에서 "그대로 복원 > 회전 복원"인 사진 수와 평균 신뢰도. 참고로 부호 검정 p도 적는다.
    - 선명 대조군 `summary_sharp.csv`, `sharp_matching.csv`: 같은 클래스·IoU ≥ 0.5로 복원 전후 탐지를 짝지어 유지·손실·새로 생김을 세고, 신뢰도 변화와 입력 대비 PSNR을 적는다.
    - 전체 탐지 `detections.csv`
  - 그림: 14장 × 백본 2 × 크기 2를 모두 저장한다(고르지 않음). 한 줄 [입력 | 그대로 복원 | 회전 복원 | TTA]에 탐지 박스를 그렸다(파랑 = train, 주황 = person, 회색 = 기타).
  - 크롭 그림의 영역은 결과를 보고 고르지 않고 규칙으로 정한다. 그 사진·크기에서 모든 조건과 두 백본의 train 박스를 합친 영역에 여백 15%를 더한다. train이 한 번도 탐지되지 않으면 전체 이미지를 쓴다(`crop_regions.csv`). 확대는 최근접 보간으로 해서 선명화 효과가 생기지 않게 했다.
- 시험: 사진이 서버에 아직 없어서, COCO 이미지 4장을 임시 이름으로 바꿔 scratchpad에서 코드 경로만 확인했다. 그 결과는 실험 결과가 아니고 저장하지 않았다.

### 실행과 결과 (2026-12-21)

- 사진 업로드 후 13:49에 `scripts/realdata_eval.py`를 실행했다(46초, exit 0). 계획한 블러 7장·선명 7장이 모두 있었다. `realdata/`에는 B·C·D 그룹 사진 27장도 함께 올라왔지만, 이번 요청 범위가 아니므로 쓰지 않았다(스크립트가 `A_train__`, `E_sharp__`만 읽는다).
- 입력 확인: 14장 모두 EXIF 회전값 1(이미 똑바로 저장됨). 640 px 입력을 직접 열어 기차 블러가 수평인 것을 확인했다.
- 새 스크립트 `scripts/make_realdata_md.py`: CSV에서 숫자를 읽어 `experiments/realdata/REALDATA_RESULTS.md`를 만든다. 결과에 의존하는 문장은 `claim()`으로 데이터와 맞는지 확인한다.
- 결과 요약(판단 기준은 실험 전에 정한 "기차 conf ② 그대로 복원 > ③ 회전 복원인 사진 수"):
  - 640 px 주 4장: MobileNet 0/4, Inception 1/4. 합성 실험의 방향 효과(그대로 복원이 유리)는 나타나지 않았다.
  - MobileNet 640 px는 4장 모두 회전 복원이 높았지만 차이가 작고(평균 −0.035), 1280 px에서는 2 대 2였다. 반대 방향이라고 말할 근거도 없어서 "확인할 수 없음"으로 기록했다.
  - 복원 없이도 7장 중 6장에서 기차가 탐지됐고, 그대로 복원은 평균 conf를 오히려 조금 낮췄다.
  - 선명 대조군: 27개 탐지 중 조건마다 1~2개 사라짐, 짝지은 탐지의 conf 변화 ±0.01 미만, 입력 대비 PSNR 42.7~46.2 dB.
- 그림 112장(14장 × 백본 2 × 크기 2 × 전체/확대)을 고르지 않고 모두 저장했다(`experiments/realdata/figures/`, 약 446 MB).

### 공개 저장소용 그림: 얼굴·번호판 모자이크 (2026-12-21)
GitHub 저장소가 공개라서, 사람을 알아볼 수 있는 실제 사진 그림은 올리지 않고 모자이크한 사본을 따로 만들었다. 실험 결과(CSV, `inputs/`, `figures/`)는 바꾸지 않았다.
- `scripts/realdata_public_figures.py`(신규): 가릴 영역 기록 → 재현 검증 → 모자이크 사본 생성. 검증이 하나라도 어긋나면 사본을 쓰지 않고 멈춘다.
  - 영역: YuNet 얼굴 검출(`weights/face/face_detection_yunet_2023mar.onnx`, OpenCV Zoo에서 새로 내려받음, git 제외) 18개를 눈으로 확인해 사람 얼굴 11개를 채택하고 7개(신호등, 표지판, 팔짱 낀 팔, 개, 고양이)를 제외했다. 검출기가 놓친 작은 행인·뒤돌아선 사람의 머리와 번호판 등 28곳은 직접 표시했다. 좌표와 사유는 `experiments/realdata/face_regions.json`에 있다.
  - 재현 검증: 복원과 탐지를 다시 계산해 탐지 196/196세트가 `detections.csv`와 같고, 모자이크 없이 합성한 그림 112/112장이 기존 `figures/`와 픽셀 단위로 같다(`public_figures_check.json`).
  - 모자이크는 탐지 후, 상자를 그리기 전에 넣었다. 상자와 confidence는 원본 이미지의 값이다. 그림 제목 아래에 이 사실을 적었다.
  - 출력: `experiments/realdata/figures_public/<크기>/<백본>/` 112장, 실행 354초.
- `scripts/make_realdata_md.py`: 8절(그림)과 9절(파일)에 공개용 사본 설명을 추가했다. 결과 숫자와 해석은 그대로다.
- `.gitignore`: `realdata/`를 `/realdata/`로 고쳤다(이전 패턴은 `experiments/realdata/` 결과 파일까지 제외했다). 용량이 큰 `figures_public/1280/`(265 MB)은 제외하고 640 px 사본(72 MB)만 올린다.
- 실내 인물 사진 `iPhone_IMG_8082`의 그림 4장은 모자이크한 사본도 공개 저장소에서 뺐다(`.gitignore`에 추가). 로컬 파일과 결과 수치(표, CSV)는 그대로다.
