"""README.md text for presentation_assets/ (used by scripts/build_presentation_assets.py).

Only descriptions of what each file shows; numbers are left to the result documents (which are generated from the
CSV files and checked automatically), so this README cannot disagree with the data.
"""
import os


def _count(out, rel, ext=None):
    p = os.path.join(out, rel)
    if not os.path.isdir(p):
        return 0
    return sum(1 for f in os.listdir(p) if ext is None or f.endswith(ext))


def readme(out, rq4_done, q12_same):
    c = lambda rel, ext=None: _count(out, rel, ext)  # noqa: E731
    L = []
    w = L.append
    w('# 발표 자료 모음 (DeblurGAN-v2 디블러링과 YOLO 객체 탐지, RQ1~RQ4)\n')
    w('딥러닝 응용 기말 프로젝트의 발표용 자료입니다. 원래 파일은 바꾸지 않고 **복사**해서 모았습니다. 각 파일의 원래 위치와 '
      '체크섬은 `MANIFEST.csv`에 있습니다(복사본이 원본과 같은지 바이트 단위로 확인함).\n')
    w('## 진행 상태\n')
    w('| 연구 질문 | 내용 | 상태 | 핵심 문서 |\n|---|---|---|---|')
    w('| RQ1 | 블러 강도·종류(선형/궤적, 5단계)와 복원 방법에 따른 YOLO 탐지 회복 | 완료 | `RQ1_RQ2/RESULTS.md` 1절 |')
    w('| RQ2 | 블러(24 dB) + 노이즈(salt & pepper, Gaussian)에서 처리 방법에 따른 탐지 회복 | 완료 | `RQ1_RQ2/RESULTS.md` 2절 |')
    w('| RQ3 | 객체 종횡비 × 모션 블러 방향이 탐지·디블러링에 미치는 영향 | 완료(AI 편집 이미지 실험만 미완료: 이미지 없음) | '
      '`RQ3/RQ3_RESULTS.md` |')
    w(f'| RQ4 | 회전 기반 추론(TTA, 순차 복원)으로 DeblurGAN-v2의 방향 편향 완화 | '
      f'{"완료" if rq4_done else "**진행 중(미완료)**: 계획서만 포함, 결과는 실험 종료 후 추가"} | '
      f'`RQ4/{"RQ4_RESULTS.md" if rq4_done else "STATUS.md"}` |\n')
    w('## ChatGPT에서 발표 자료를 만들 때 추천 순서\n')
    w('1. 각 RQ의 결과 문서(`RQ1_RQ2/RESULTS.md`, `RQ3/RQ3_RESULTS.md`, RQ4는 상태에 따라 계획서 또는 결과 문서)를 먼저 올려 '
      '내용을 요약하게 합니다. RQ3 문서의 14절(발표 핵심 결론)과 15절(예상 질문)은 바로 슬라이드로 옮길 수 있습니다.')
    w('2. 그래프는 아래 "슬라이드 추천" 표시가 있는 것부터 쓰세요. PNG는 슬라이드용, SVG는 확대해도 깨지지 않는 벡터 그림입니다.')
    w('3. 수치는 결과 문서와 `csv/` 폴더의 값을 그대로 쓰세요. 결과 문서의 수치는 CSV에서 자동으로 만들고 검산한 값입니다. '
      'ChatGPT가 숫자를 바꾸거나 반올림을 다르게 하지 않았는지 마지막에 확인하세요.')
    w('4. 그림 속 글자는 영어입니다(서버에 한글 글꼴이 없어서). 슬라이드에서는 이 README의 설명을 한국어 캡션으로 쓰면 됩니다.\n')

    w('## 폴더 구성\n')
    w('```')
    w('presentation_assets/')
    w('├── README.md                  이 파일')
    w('├── MANIFEST.csv               파일별 원래 위치, 크기, SHA-256, 원본과 동일 여부')
    w('├── 00_project_overview/       프로젝트 전체 요약 HTML(쉬운 설명 페이지)')
    w('├── 01_environment/            실행 환경·모델 설정(environment.md), 설정 파일 사본')
    w(f'├── RQ1_RQ2/                   결과 문서, csv/, graphs/(PNG+SVG {c("RQ1_RQ2/graphs", ".png")}개), '
      f'examples/(비교 이미지 {c("RQ1_RQ2/examples/success_failure") + c("RQ1_RQ2/examples/scene_blur") + c("RQ1_RQ2/examples/scene_noise")}개)')
    w(f'├── RQ3/                       결과 문서, csv/, graphs/(PNG {c("RQ3/graphs", ".png")}개 + SVG), '
      f'examples/(사례 {c("RQ3/examples", ".png")}개), eda_representative/')
    w('└── RQ4/                       ' + ('결과 문서, csv/, graphs/, examples/' if rq4_done else 'STATUS.md, 실험 계획서(결과는 추후 추가)'))
    w('```\n')

    w('## 00_project_overview, 01_environment\n')
    w('| 파일 | 내용 |\n|---|---|')
    w('| `00_project_overview/project_summary.html` | 프로젝트 주제·개요·RQ1~2 결과를 한 페이지로 정리한 HTML(브라우저로 열기) |')
    w('| `00_project_overview/explainer/index.html` | 모르는 사람도 이해할 수 있게 쓴 쉬운 설명 페이지(`img/`의 예시 이미지 사용) |')
    w('| `01_environment/environment.md` | GPU, 소프트웨어 버전, 모델 가중치(파일 크기·SHA-256), 평가 설정 |')
    w('| `01_environment/rq3_config.json` | RQ3 실험 설정 전체 |')
    w('| `01_environment/deblurgan_config.yaml` | DeblurGAN-v2 모델 설정 파일 사본 |\n')

    w('## RQ1·RQ2 (`RQ1_RQ2/`)\n')
    w('- 실험: COCO val2017 1,000장에 블러(선형·궤적, PSNR 28~20 dB 5단계)와 노이즈를 넣은 뒤, 복원 없음 / DeblurGAN-v2 '
      'MobileNet·Inception / Wiener·Richardson-Lucy(실제 커널을 안다고 가정)로 처리하고 YOLO11n으로 탐지했습니다.')
    w('- 핵심 메시지(자세한 수치는 `RESULTS.md`): 블러가 강해질수록 탐지가 급격히 떨어지고, DeblurGAN-v2가 그 일부를 되찾습니다. '
      'PSNR 같은 화질 지표만으로는 탐지 회복을 다 설명하지 못합니다.\n')
    w('| 파일 | 무엇을 보여 주나 | 슬라이드 |\n|---|---|---|')
    w('| `graphs/q1_map` | RQ1. 블러 강도(5단계)에 따른 mAP50-95. 왼쪽 선형, 오른쪽 궤적 블러, 선 하나가 복원 방법 하나. '
      '궤적 20 dB는 커널이 극단적으로 커서 따로 표시 | 추천 |')
    w('| `graphs/q1_gap` | RQ1. "메운 비율" = (방법의 mAP − 복원 없음 mAP) / (선명 원본 mAP − 복원 없음 mAP). '
      '블러로 잃은 성능 중 몇 %를 되찾았는지 | 추천 |')
    w('| `graphs/q2_map` | RQ2. 노이즈 세기에 따른 mAP50-95. 패널 = 블러 종류 × 노이즈 종류, 선 = 처리 방법'
      '(처리 없음 / 디블러링만 / median 필터 후 디블러링) | 추천 |')
    w('| `graphs/scatter_restoration_vs_map` | 모든 조건에서 PSNR·SSIM·LPIPS(가로축)와 mAP50-95(세로축)의 관계. '
      '화질 지표가 좋아도 탐지가 같이 좋아지지 않는 경우를 보여 줌 | 추천 |')
    w('| `examples/success_failure/<조건>.png` | **YOLO 탐지 결과 이미지.** 고정 10장 중 DeblurGAN-v2 MobileNet이 복원 없음보다 '
      '맞힌 물체 수(ΔTP)를 가장 많이 늘린 이미지(위)와 가장 적게 늘린 이미지(아래). 열: 선명 / 블러 / MobileNet / '
      'Inception / Wiener / R-L, 노란 상자 = YOLO 예측(점수 ≥ 0.25), 제목 = PSNR, TP/GT | 추천(블러 24 dB) |')
    w('| `examples/scene_blur/<id>_<blur>.png` | 같은 장면을 블러 5단계(행) × 처리 방법(열)으로 비교. 가장 큰 물체 주변 확대, '
      '제목 = 전체 이미지 PSNR과 TP/GT(상자는 그리지 않음) | 원본·블러·복원 비교용 |')
    w('| `examples/scene_noise/<id>_<blur>.png` | 같은 장면을 노이즈 단계 × 처리 방법으로 비교 | RQ2 설명용 |')
    w('| `csv/results_all_runs.csv` | 모든 평가 run의 지표(mAP, P/R, PSNR/SSIM/LPIPS, 처리 시간). `ft_adv*_v1bn8`, '
      '`pretrained_mobilenet` 행은 방향 전환 전(미세조정 단계) 기록이라 RQ1·RQ2 결과에 쓰지 않음 | 원자료 |')
    w('| `csv/q1_table.csv`, `csv/q2_table.csv` | RQ1·RQ2 표(그래프와 RESULTS.md의 출처) | 원자료 |')
    w('| `csv/scatter_corr.csv` | 화질 지표와 mAP50-95의 상관계수 | 원자료 |')
    w('| `csv/blur_levels_summary_5level.csv` | 블러 5단계의 커널 파라미터와 실제 PSNR | 원자료 |')
    note = '같음' if q12_same and all(q12_same.values()) else '확인 필요'
    w(f'\nRQ1·RQ2 그래프는 같은 CSV로 그래프 스크립트(`scripts/summarize_q12.py`)를 다시 실행해 300 dpi PNG와 SVG로 만든 '
      f'것입니다(원본 그림은 150 dpi PNG뿐이었음). 다시 만든 표가 원본 CSV와 바이트 단위로 {note}을 확인했습니다.\n')

    w('## RQ3 (`RQ3/`)\n')
    w('- 실험: 같은 1,000장(객체 7,574개)에 방향(0°/45°/90°/135°)과 길이(11/21/31 px)를 고정한 선형 블러를 넣고, 복원 없음 / '
      'MobileNet / Inception → YOLO11n. 객체 하나하나의 탐지 여부를 추적하고, 이미지 단위 부트스트랩으로 95% 신뢰구간을 계산했습니다.')
    w('- 핵심 메시지(수치는 `RQ3_RESULTS.md` 9·11·14절): (1) 블러만 있을 때 가로로 긴 물체는 수직 블러에 더 약하다(효과는 작음). '
      '(2) DeblurGAN-v2는 수직 블러를 덜 복원해 방향 격차를 새로 만들고, 입력을 90° 돌려 복원하면 부호가 뒤집힌다. '
      '(3) 실패는 절대 블러 길이보다 물체 크기 대비 길이로 더 잘 설명되지만, 방향을 반영한 RBL은 오히려 나빴다.')
    w('- 각도 약속: 0° = 수평(—), 45° = \\, 90° = 수직(|), 135° = /. ΔR = Recall(0°) − Recall(90°): 양수면 수직 블러가 더 해롭다. '
      '형태 그룹: 극세로형 EV(AR ≤ 0.5), 세로형 V, 정사각형에 가까움 S(0.8~1.25), 가로형 H, 극가로형 EH(AR ≥ 2).\n')
    w('| 파일 | 무엇을 보여 주나 | 슬라이드 |\n|---|---|---|')
    w('| `graphs/kernels`, `graphs/direction_demo` | 12개 블러 커널(4방향 × 3길이)과 각도 정의 예시 | 실험 설계 |')
    w('| `graphs/fig1_log_ar_hist` | 평가 객체 7,574개의 log2 종횡비 분포와 형태 그룹 경계 | 데이터 소개 |')
    w('| `graphs/fig_eda_class_ar` | 클래스별 종횡비 분포(사람은 세로형, 차는 가로형 등 클래스와 형태가 얽혀 있음) | 교란 변수 설명 |')
    w('| `graphs/fig2_heatmap_L11/L21/L31` | 형태 그룹(행) × 블러 방향(열)의 recall. 패널 = 복원 없음 / MobileNet / Inception | 추천(21 px) |')
    w('| `graphs/fig3_recall_vs_log2ar_L21` | 종횡비(가로축)에 따른 방향별 recall 곡선(21 px) | 보조 |')
    w('| `graphs/fig4_dR_vs_log2ar` | 핵심 그림. 종횡비에 따른 ΔR(0° − 90°). 윗줄 = 0° vs 90°, 아랫줄 = 45° vs 135° 대조군. '
      '블러만 있을 때는 넓은 박스일수록 ΔR이 커지고(가설 방향, 작은 효과), 복원 후에는 곡선 전체가 위로 올라감(복원 모델의 방향 편향) | 추천 |')
    w('| `graphs/fig5_gap_dumbbell` | 형태 그룹별 0°/90° recall을 점 두 개로 비교(블러 vs 복원) | 추천 |')
    w('| `graphs/fig6_failure_vs_rbl`(+`_restored`) | 선명할 때 찾던 물체의 블러 후 실패율을 가로축(절대 길이 / 크기 대비 길이 / '
      'RBL)을 바꿔 그림. 크기 대비 길이에서 네 방향 곡선이 거의 겹침 | 추천(RQ3-5) |')
    w('| `graphs/fig7_within_class_flip_L21` | 같은 클래스 안에서 세로형 vs 가로형(면적 매칭)의 0°/90° recall | RQ3-4 |')
    w('| `graphs/figS_image_metrics` | 방향·길이·방법별 PSNR, SSIM, LPIPS, mAP(복원 후 90°는 PSNR은 비슷한데 mAP가 낮음) | 보조 |')
    w('| `examples/case_<규칙>.png` | **원본·블러·복원 비교 + YOLO 탐지 결과.** 7개 패널: 선명, 수평(H) 블러, 수직(V) 블러, '
      'H+MobileNet, V+MobileNet, H+Inception, V+Inception. 흰 점선 = 정답(GT), 실선 = 매칭된 YOLO 예측(점수 ≥ 0.25, IoU ≥ 0.5), '
      '놓친 경우 점선 = 가장 가까운 같은 클래스 후보와 그 점수. 사례는 규칙으로 정하고 시드 고정 무작위로 골랐다(손으로 고르지 않음) | 추천 |')
    w('| `examples/case_consistent_*`, `case_contrary_*` | 가설과 맞는 사례 / 반대 사례(둘 다 넣어 균형 있게) | 추천 |')
    w('| `examples/case_deblur_success`, `_failure`, `_lost` | 복원이 살린 사례 / 못 살린 사례 / 블러에서는 찾았는데 복원 후 놓친 사례 | 추천 |')
    w('| `examples/case_same_class_person_V/H` | 같은 사람 클래스의 세로형·가로형 박스 비교 | 보조 |')
    w('| `eda_representative/<class>.png` | 클래스별 세로형·가로형 박스의 무작위 표본(박스 비율 ≠ 자세라는 한계를 보여 줌) | 한계 설명 |')
    w('| `csv/metrics/*.csv` | 조건별 이미지 지표(condition_metrics), 그룹별 recall(group_recall), 방향 격차(directional_gap), '
      '격차 감소(gap_reduction), 회복률(recovery_rate), 객체 전이 확률(transition_probs). 모두 95% CI 포함 | 원자료 |')
    w('| `csv/statistics/*.csv` | 주 검정(primary_tests), 대비(contrasts), GLM, RBL 모형 비교, 클래스 내 형태 반전 등 | 원자료 |')
    w('| `csv/runs_results.csv` | 36개 run의 공식 지표(mAP, P/R, PSNR 등) | 원자료 |')
    w('| `csv/rot90_diagnostic_summary.csv` | 입력을 90° 돌려 복원한 사후 진단 결과 | RQ4의 출발점 |')
    w('| `csv/kernel_check.csv`, `example_regeneration_check.csv`, `object_level_consistency_check.csv`, `regression_check.json` '
      '| AI가 작성한 코드의 검증 기록(커널, 사례 이미지 재생성, 객체 매칭 = 공식 TP, 기존 결과 회귀 검사) | AI 활용·검증 |\n')

    w('## RQ4 (`RQ4/`)\n')
    if rq4_done:
        w('- 완료. 결과는 `RQ4_RESULTS.md`(26절: 가설별 판정, 발표용 요약 24절, 예상 질문 25절 포함)에 있습니다. 발표 슬라이드는 '
          '24절(발표용 핵심 내용)과 19절(가설 판정표)부터 보면 됩니다.')
        w('- 비교한 방법(모두 재학습 없음): 0 블러만, A 표준 복원 G(x), B 90° 회전 복원 R⁻¹G(Rx), C 회전 TTA(A와 B의 평균), '
          'D 두 번 표준 복원 G(G(x)), E 회전 순차 복원 R⁻¹G(R·G(x))(제안 방법), F 역순 G(R⁻¹G(Rx)). G는 DeblurGAN-v2 생성기, '
          'R은 90° 회전.')
        w('- 그림은 PNG(300 dpi)와 SVG가 함께 있습니다. 모든 그림의 숫자는 `csv/`의 파일에서 그렸습니다.\n')
        w('| 파일 | 내용 | 발표 활용 |')
        w('|---|---|---|')
        for f, d, u in [
            ('graphs/fig1_pipelines', '여섯 방법(A~F)의 처리 과정 비교도', '방법 소개(추천)'),
            ('graphs/fig2_direction_recall_L21', '21 px, 방법별 4방향 recall(95% CI)', '핵심 결과(추천)'),
            ('graphs/fig3_abs_gap_L21', '방법별 수평·수직 격차 \\|R0° − R90°\\|(95% CI), 회색 눈금은 45° vs 135° 대조군',
             'H1 결과(추천)'),
            ('graphs/fig4_mean_vs_gap_L21', '평균 recall(세로) vs 방향 격차(가로). 왼쪽 위가 이상적', '한 장 요약(추천)'),
            ('graphs/fig5_mean_vs_worst_L21', '방법별 4방향 평균 recall과 최악 방향 recall', 'TTA vs 순차 복원 비교'),
            ('graphs/fig6_length_sensitivity', '블러 길이 11/21/31 px에 따른 평균 recall과 격차', '강도별 결과'),
            ('graphs/fig7_ar_heatmap_L21', '물체 형태 그룹 × 방법의 ΔR 열지도(부호 있음 / 절댓값)', '형태별 분석'),
            ('graphs/fig8_single_vs_compound', '단일 블러 vs 복합 블러(PSNR 맞춤)에서 A 대비 이득', 'H5 결과'),
            ('graphs/fig9_quality_vs_detection', 'PSNR 변화 vs recall 변화(90개 비교)', 'H7(화질 ≠ 탐지)'),
            ('graphs/fig10_accuracy_vs_cost', '처리 시간 vs 성능', '실용성'),
            ('graphs/fig11_object_transitions', '물체 단위 전이(유지·추가·손실·지속 실패)', '평균 뒤의 재분배'),
            ('graphs/figS1_holdout_direction_recall', '독립 holdout 791장의 4방향 recall', '재현성'),
            ('graphs/figS2_sharp_original', '선명 원본에 복원을 적용했을 때(과복원)', 'H6 결과'),
            ('graphs/figS3_compound_recall', '복합 블러 종류별 recall', '보조'),
            ('examples/case<번호>_*.png', '정성 사례 7유형(규칙 + 시드 0 무작위 선택, 실제 출력을 다시 생성, 편집 없음). 하늘색 실선 = '
             '대상 GT, 빨간 점선 = 같은 클래스 YOLO 탐지(score ≥ 0.25)', '사례 소개'),
            ('csv/metrics, csv/statistics', '방향 지표, A 대비 차이, 복합 블러, 형태별, 전이, 선명 원본 / 주 검정, 가설 판정', '원자료'),
            ('csv/latency', '처리 시간 원자료와 요약, 측정 환경', '실용성'),
            ('csv/calibration', '복합 블러 길이 보정(평균 PSNR 맞춤)', '실험 설계'),
            ('csv/verification', '단위 검사, RQ3 결과 재현 비교, 객체 매칭 일치, 재사용 목록, holdout ID 중복 검사, 문서 수치 출처',
             'AI 활용·검증'),
        ]:
            w(f'| `{f}` | {d} | {u} |')
        w('')
    else:
        w('- **진행 중(미완료).** 아직 결과가 없습니다. 지금은 결과를 보기 전에 고정한 실험 계획서(`RQ4_EXPERIMENT_PLAN.md`)와 '
          '고정 시각·해시(`plan_lock.json`), 진행 상태(`STATUS.md`)만 들어 있습니다.')
        w('- 비교하는 방법: Standard G(x), 90° 회전 복원 F(x), 회전 TTA(두 결과 평균), Double Standard G(G(x)), '
          'Rotation Sequential F(G(x))(제안 방법), Reverse Sequential G(F(x)).')
        w('- 실험이 끝나면 결과 문서·CSV·그래프·사례 이미지를 이 폴더에 추가하고 zip을 다시 만듭니다.\n')

    w('## 넣지 않은 것\n')
    w('- 원본 데이터셋(COCO 이미지, `experiments/data`), 모델 체크포인트(`weights/`), 대량의 중간 복원 이미지(`experiments/eval/restored`, 약 7 GB)')
    w('- run별 전체 예측 JSON(`detections/`), 객체 단위 원자료(`object_level.csv`): 용량이 크고 발표에는 요약 CSV로 충분함')
    w('- `experiments/eval/summary`(question_B/C), `experiments/eval/figures`: 방향 전환 전 폐기한 v1 미세조정 모델로 만든 그림이라 제외')
    w('- `doc_images/`: DeblurGAN-v2 원 저장소의 그림(이 프로젝트의 결과가 아님)\n')
    return '\n'.join(L) + '\n'
