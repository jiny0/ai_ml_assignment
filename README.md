# AI/ML Final Project: 한국수어 문장 분류 (3D 키포인트 + MLP)

YouTube 수어 영상에서 MediaPipe로 3D 포즈·손가락 키포인트를 추출하고, 영상 단위 교차검증으로 실험을 반복해
**한국수어 인사 문장 3개**를 분류하는 MLP를 만듭니다. 결과는 데모 영상과 Unity 재생으로 확인합니다.

| 클래스 (폴더 이름) | 문장 | 수어 구성 |
|---|---|---|
| `hello` | 안녕하세요 | 잘 + 있다 |
| `nice_to_meet_you` | 만나서 반갑습니다 | 만나다 + 반갑다 |
| `please_regards` | 잘 부탁드립니다 | 잘 + 부탁 |

```
YouTube 영상 → MediaPipe 3D 포즈(33) + 손가락(21×2) → 30프레임 창 → 우세손 정렬·특징 → MLP → 문장 판정 → 데모 영상 / Unity
```

**결과 요약** (최종 모델 = Exp 11)
- 원본 영상 단위 leave-one-video-out 교차검증 (21개 영상, 23구간, 시드 3개): **문장 정확도 1.000** (베이스라인 0.350), 클립 정확도 0.799 (베이스라인 0.312)
- 직접 촬영한 테스트 영상 3개 (학습에 없는 사람·장소, 1개는 대각선 촬영): **문장 9/9 정답**, 클립 0.746

## Repository Structure

```
ai_ml_assignment/
├── README.md
├── requirements.txt
├── AI_ML_Python_Final/final_project/
│   ├── environment.yml                     # conda 환경 (선택)
│   ├── scripts/
│   │   ├── p1_create_raw_keypoints.py      # YouTube 다운로드(yt-dlp) + 구간별 포즈·손가락 추출, 동작 경계 후보
│   │   ├── p1_2_post_processing.py         # (Assignment 3) 높이 보정 + 추가 후처리, 지표·그래프
│   │   ├── p2_create_dataset.py            # 창 자르기 → 데이터셋 / 교차검증용 클립 파일
│   │   ├── p3_train_mlp.py                 # 베이스라인 학습, 교차검증 실험, 최종 모델 학습, 결과 요약
│   │   └── p4_predict.py                   # 테스트 영상 예측 → 데모 영상, 타임라인, 테스트 혼동 행렬, Unity CSV
│   ├── utils/viser_test.py                 # 브라우저 3D 스켈레톤 뷰어 (viser)
│   ├── checkpoints/
│   │   ├── final_model.pth                 # 최종 모델 (Exp 11)
│   │   ├── final_config.json               # 최종 모델의 전처리·하이퍼파라미터 (p4가 읽음)
│   │   └── best_mlp.pth                    # 제공 베이스라인 (Exp 0)
│   ├── data/
│   │   ├── video_sources.md                # 학습 영상 출처·구간·거울모드, 후보 목록
│   │   ├── raw_keypoints/{클래스}/*.npz     # 포즈 33관절 (frame, landmark, x, y, z, visibility)
│   │   ├── raw_hands/{클래스}/*.npz         # 손가락 (T, 2손, 21점, xyz), 같은 파일 이름
│   │   ├── composed_keypoints/             # 단어 영상을 이어 붙인 구간 (Exp 11a, 학습에 안 씀)
│   │   ├── multi_keypoints/                # 두 문장이 이어지는 영상 전체 (경계 확인용)
│   │   ├── dataset/                        # 클립 파일 (*.npz), labels.json
│   │   ├── unit_boundaries.csv             # 구간별 동작 경계 (Exp 12, 사람이 확인)
│   │   ├── test_segments.csv               # 테스트 영상의 문장 구간 (정답)
│   │   ├── test_keypoints/                 # 테스트 영상의 키포인트 (영상은 올리지 않음)
│   │   └── output/                         # 예측 CSV·타임라인, 경계 확인 그림, (A3) 후처리 결과
│   └── results/
│       ├── experiments.md                  # 실험 기록 (진단 → 변경 → 결과 → 해석)
│       ├── summary.md, experiment_progress.png   # 실험 전체 요약표·그래프
│       ├── {실험}/                          # cv_result.json, 혼동 행렬 (클립·문장)
│       └── test/                           # 직접 촬영 테스트 결과
└── AI_ML_Unity_Final/UnityProject/         # Unity 6 (6000.0.57f1) 시각화 프로젝트
```

> 영상 파일(YouTube 원본, 직접 촬영 테스트 영상, 데모 영상)은 저장소에 올리지 않습니다. 키포인트와 라벨만 포함합니다.

## 1. Installation

**Python 3.10** (conda 환경 `ai_ml_final`, Windows 11에서 테스트)

```bash
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

> `AI_ML_Python_Final/final_project/environment.yml`로 같은 환경을 만들 수도 있습니다: `conda env create -f AI_ML_Python_Final/final_project/environment.yml`
> (environment.yml에는 PyTorch가 없으므로 `pip install torch==2.8.0 torchvision==0.23.0`을 추가로 실행하세요.)

이후 모든 명령은 Python 프로젝트 폴더에서 실행합니다.

```bash
cd AI_ML_Python_Final/final_project
```

## 2. Data Acquisition & Post-Processing (Assignment 3)

**① 3D 키포인트 추출**: Assignment 3에서는 영상 전체를 추출했습니다 (`p1_create_raw_keypoints.py`의 `main()` 첫 주석 참고). Final Project에서는 같은 함수에 구간·거울모드를 추가해 `SIGN_SOURCES`의 수어 구간만 추출합니다 (3장).

```python
video_path, name = download_youtube(url)
extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
```

- 영상은 `data/raw_videos/`, 키포인트는 `data/raw_keypoints/{영상이름}.npz`에 저장됩니다. Assignment 3의 결과는 `data/processed/`에 있어 다시 추출하지 않아도 ②를 실행할 수 있습니다.
- BlazePose `pose_world_landmarks` 사용: 단위 m, 골반 중심이 원점, y-up.
- 원본 영상은 저작권 때문에 저장소에 올리지 않았습니다. 위 명령으로 다시 받을 수 있습니다.

**② 후처리**: 제공된 높이 보정과 추가 후처리(bonus)를 함께 실행하고 지표와 그래프를 만듭니다.

```bash
python scripts/p1_2_post_processing.py --no-vis
```

| 옵션 | 설명 |
|---|---|
| `--no-vis` | 마지막 viser 재생 생략 (없으면 터미널에 표시되는 주소에서 재생, Ctrl+C로 종료) |
| `--no-bonus` | 제공된 후처리만 실행 |
| `--no-foot-lock` | bonus 5단계(발 고정) 끄기 |
| `--cutoff 6` | 저역통과 필터 기준 주파수 (Hz) |

**Bonus 후처리 단계** (`create_bonus_target`)

1. 이상치 보간: 관절 속도가 median + 6·MAD를 넘는 프레임을 선형 보간
2. 저역통과 필터: Butterworth 4차 6 Hz, `filtfilt`로 양방향 적용 (위상 지연 없음)
3. 뼈 길이 고정: 뼈별 median 길이(좌우 대칭)로 골반 → 말단 순서로 재투영
4. 바닥 보정: 발목·뒤꿈치·발끝(27~32) 최저점을 y = 0으로 → clamp 불필요
5. 발 고정: 접지된 발이 미끄러진 만큼 몸 전체의 수평 위치(x, z)를 보정

## 3. Final Project: 다시 실행하는 순서

저장소에 키포인트·클립·모델이 모두 들어 있으므로 **②부터 바로 실행할 수 있습니다.** ①은 처음부터 다시 만들 때만 필요합니다.

```bash
# ① 키포인트 추출 (선택): 학습 영상 다운로드 + 구간별 포즈·손가락 추출 (약 10분)
python scripts/p1_create_raw_keypoints.py

# (Assignment 3 후처리: 최종 모델은 쓰지 않음 — 아래 참고)
python scripts/p1_2_post_processing.py --no-vis

# ② 데이터셋: 30프레임 창(stride 15), 포즈 99 + 손가락 126 → data/dataset/all_clips_hands_T30.npz
python scripts/p2_create_dataset.py --seq-length 30 --hands

# ③-a 교차검증 (최종 설정, 약 3분) → results/exp11_more_data/
python scripts/p3_train_mlp.py --cv --norm --joints none --dominant --clips all_clips_hands_T30.npz --seeds 0 1 2 --tag exp11_more_data

# ③-b 최종 모델 학습 (모든 구간) → checkpoints/final_model.pth, final_config.json
python scripts/p3_train_mlp.py --final --norm --joints none --dominant --clips all_clips_hands_T30.npz

# ④ 테스트 결과 재현 (영상 없이 저장된 테스트 키포인트로, 아래 4장)
python scripts/p4_predict.py --segments data/test_segments.csv --from-keypoints
```

**학습 데이터** (`p1_create_raw_keypoints.py`의 `SIGN_SOURCES`, 출처는 [data/video_sources.md](AI_ML_Python_Final/final_project/data/video_sources.md))
- YouTube 수어 영상 21개에서 문장 구간 23개: hello 10 / nice_to_meet_you 8 / please_regards 5, 채널 기준 14곳(유손생·큰손요정 등 5개 채널은 영상 2~3개씩 사용. 일부 영상은 두 문장을 이어서 하므로 구간을 나눠 두 클래스에 사용)
- 구간마다 시작·끝 초와 거울모드 여부를 지정하고, 거울모드 영상은 좌우를 되돌려 추출
- 포즈: BlazePose `pose_world_landmarks` (33관절, m, y-up) · 손가락: MediaPipe Hands `hand_world_landmarks` (21점 × 2손, 손 중심 기준 m). 왼손·오른손은 포즈 손목과의 거리로 정함

**최종 모델 (Exp 11)**
| 항목 | 값 |
|---|---|
| 입력 텐서 | **(30, 126)** = 30프레임(1초) × [왼손 21점 xyz + 오른손 21점 xyz] |
| 전처리 | 손이 안 잡힌 프레임은 시간 보간, 손 좌표 ×10, **우세손 정렬**(창마다 더 많이 움직이는 손목을 오른손 자리로 좌우 반전) |
| 모델 | 제공 `ActionMLP`: Flatten 3780 → 128 → 64 → 3 (ReLU), 파라미터 49.2만 개 |
| 학습 | Adam lr 0.001, batch 16, 30 epochs, CrossEntropy, 마지막 에폭 모델 사용 |
| 문장 판정 | 구간(영상)의 30프레임 창 확률을 평균해 argmax |
| 클립 수 | 123 (21개 영상) |

**평가 방식**: 같은 영상에서 나온 클립이 학습과 검증에 나뉘지 않도록 **원본 영상 단위 leave-one-video-out 교차검증**(시드 3개)을 씁니다.
주 지표는 **문장(구간) 단위 정확도**입니다. 안녕하세요와 잘 부탁드립니다는 첫 동작('잘')이 같아 1초 창만으로는 구분할 수 없으므로(첫 창 정확도 0.40–0.62, 마지막 창 1.00), 문장 전체를 보고 판정하는 것이 과제에 맞습니다. 클립(1초 창) 정확도는 보조 지표로 함께 보고합니다.

**최종 모델이 Assignment 3 후처리(p1_2)를 쓰지 않는 이유**: 후처리는 다리·발·바닥 보정(발 고정, 바닥 높이)이 중심인데, 수어 분류에서는 다리를 빼야 성능이 올랐고(Exp 3) 최종 모델은 손가락 좌표만 씁니다(Exp 8). 손가락은 손 중심 좌표라 바닥 보정과 무관합니다.

**p3 옵션** (`python scripts/p3_train_mlp.py -h`)
| 옵션 | 설명 |
|---|---|
| (없음) | 제공 베이스라인 학습 (`X_train.npy` 등 단일 분할) → `best_mlp.pth` |
| `--cv --seeds 0 1 2 --tag 이름` | 영상 단위 교차검증 → `results/이름/` |
| `--final` | 모든 구간으로 최종 모델 학습 |
| `--clips 파일` | 클립 파일 (`p2 --seq-length N [--hands]` 로 생성) |
| `--norm` / `--joints {all,upper,none}` | 어깨 기준 정규화 / 관절 선택 (`none` = 손가락만) |
| `--dominant` / `--mirror-aug` / `--aug K` | 우세손 정렬 / 좌우 반전 증강 / 속도·크기·잡음 증강 K배 |
| `--model {mlp,cnn}` | 1D-CNN 비교 (Exp 5) |
| `--units` | 동작 단위 학습 + 문장 조합 판정 (Exp 12, `p2 --units` 클립) |
| `--summary` | 모든 실험 결과를 `results/summary.md`, `experiment_progress.png`로 정리 |

## 4. Demo / Test

테스트는 **직접 촬영한 영상만** 씁니다 (학습 영상과 사람·장소·카메라가 다름).

> **테스트·데모 영상은 저장소에 없습니다** (촬영자 얼굴이 나오는 개인 영상, 과제 규정상 영상 미포함). 데모 영상은 E-class에 따로 제출했습니다.
> 대신 테스트 영상에서 뽑은 **키포인트와 정보 파일**(`data/test_keypoints/{이름}.npz`, `{이름}_hands.npz`, `{이름}_meta.json`: fps·프레임 수·좌우 반전)과 정답 구간(`data/test_segments.csv`)이 들어 있어, 아래 명령으로 **영상 없이 테스트 결과를 그대로 재현**할 수 있습니다.
>
> ```bash
> python scripts/p4_predict.py --segments data/test_segments.csv --from-keypoints
> ```
>
> → 문장 9/9, 클립 0.746, `results/test/` 혼동 행렬, `data/output/predictions/` 타임라인이 다시 만들어집니다 (데모 영상은 원본 영상이 있어야 만들 수 있어 건너뜀).

아래는 새 영상으로 테스트하거나 데모 영상을 만드는 방법입니다.

**① 한 영상에 여러 문장** (현재 테스트 방식): 영상을 `data/test_videos/`에 넣고, 문장 구간을 `data/test_segments.csv`에 적습니다.

```
video,class,start,end
test1.mp4,hello,3,7
test1.mp4,nice_to_meet_you,8,13
test1.mp4,please_regards,14,19
test2.mp4,hello,4,7
...
```

```bash
python scripts/p4_predict.py --segments data/test_segments.csv --test-dir data/test_videos
# 데모 영상들을 하나로 이어 붙이기 (제출용 data/output/demo/final_demo.mp4)
python scripts/p4_predict.py --segments data/test_segments.csv --test-dir data/test_videos --concat
```

**② 영상 하나에 문장 하나**

```bash
python scripts/p4_predict.py --video data/test_videos/hello/my_hello.mp4 --label hello
python scripts/p4_predict.py --test-dir data/test_videos        # data/test_videos/{클래스}/*.mp4 전체
```

옵션: `--mirror` (전면 카메라처럼 좌우 반전된 영상), `--start` / `--end` (초), `--no-demo`, `--viser`, `--from-keypoints` (①에서 영상 대신 저장된 키포인트 사용)

**출력**
| 파일 | 내용 |
|---|---|
| `data/output/demo/{이름}_demo.mp4` | 데모 영상: 예측 문장·확신도, 클래스별 확률 막대, 정답과 맞으면 초록·틀리면 빨강 테두리 |
| `data/output/predictions/{이름}_timeline.png` | 시간에 따른 클래스 확률 (정답 구간, 틀린 구간 표시) |
| `data/output/predictions/{이름}_frames.csv` | 프레임별 확률·예측·정답 |
| `results/test/` | 테스트 혼동 행렬(문장·클립), `test_result.json` |
| `data/output/{이름}_{예측}.csv` | Unity 재생용 포즈 CSV (②에서) |

**viser로 보기** (원본 vs 후처리 나란히 재생):

```bash
python -c "import numpy as np; from utils.viser_test import PoseViser; b='Yeonjun_sticky_challenge____yeonjun__txt__shorts'; v=PoseViser(fps=30); v.play_two_sequences(np.load(f'data/processed/{b}_raw.npy'), np.load(f'data/processed/{b}_bonus.npy'))"
```

**Unity로 보기**

1. Unity Hub에서 `AI_ML_Unity_Final/UnityProject`를 엽니다 (Unity 6000.0.57f1).
2. `Assets/Scenes/BlazePose.unity` 씬을 엽니다.
3. 후처리 CSV(`data/processed/*_bonus.csv`)나 예측 결과 CSV(`data/output/*.csv`)를 `Assets/Data/csv/`에 복사합니다.
4. `BlazeDataExtraction` 컴포넌트에서 CSV를 선택하고 재생합니다.

## 5. Results

### Assignment 3: 후처리 비교 (Yeonjun "Sticky" Challenge, 611프레임, 30 fps)

| 지표 | Raw | Provided (높이 보정) | Bonus |
|---|---:|---:|---:|
| 지터: 관절 가속도 (cm/frame²) | 5.47 | 5.62 | **2.55** |
| 뼈 길이 std (cm) | 2.48 | 2.49 | **0.17** |
| clamp로 눌린 발 관절 (개) | – | 201 | **0** |
| 발 미끄러짐 (cm/frame) | 0.85 | 0.85 | **0.08** |
| 골반 높이 변화 (cm) | 0.3 | 30.7 | 28.5 |

- **Provided**: 발이 바닥에 고정되고 골반 상하 운동이 살아나지만, 발끝만 기준이라 뒤꿈치·발목이 0으로 눌리고 지터는 오히려 늘어납니다.
- **Bonus**: 바닥 침투 0을 유지하면서 지터 −53%, 뼈 길이 변동 −93%, 발 미끄러짐 −91%.
- **한계**: 원본에 전역 이동 정보가 없어 점프 높이는 복원할 수 없습니다.

| 같은 프레임 비교 | 시계열 비교 |
|---|---|
| ![skeleton compare](AI_ML_Python_Final/final_project/data/output/report_figs/skeleton_compare.png) | ![bonus timeseries](AI_ML_Python_Final/final_project/data/output/report_figs/bonus_timeseries.png) |

### Final Project: 한국수어 문장 분류

실험 과정 전체(진단 → 변경 → 결과 → 해석)는 [results/experiments.md](AI_ML_Python_Final/final_project/results/experiments.md)에 있습니다.

**실험 요약** (원본 영상 단위 leave-one-video-out 교차검증, 시드 3개 평균 ± 표준편차)

| 실험 | 바꾼 것 | 문장 정확도 (주 지표) | 클립 정확도 |
|---|---|---|---|
| Exp 1 | 베이스라인 MLP (포즈 33관절, 30프레임) | 0.350 ± 0.041 | 0.312 ± 0.037 |
| Exp 2 | 어깨 중심·어깨너비 정규화 | 0.500 ± 0.041 | 0.398 ± 0.011 |
| Exp 3 | 다리 관절 제거 (상체 23관절) | 0.550 ± 0.041 | 0.416 ± 0.023 |
| Exp 4 | 창 60프레임 | 0.467 ± 0.024 | 0.324 ± 0.013 |
| Exp 5 | 1D-CNN | 0.400 ± 0.071 | 0.370 ± 0.053 |
| Exp 6 | 손가락 21점 × 2 추가 | 0.783 ± 0.024 | 0.758 ± 0.011 |
| Exp 7 | 좌우 반전 증강 | 0.767 ± 0.024 | 0.661 ± 0.013 |
| Exp 8 | 손가락만 (포즈 제거) | 0.950 ± 0.000 | 0.798 ± 0.013 |
| Exp 9 | 우세손 정렬 | 0.967 ± 0.024 | 0.792 ± 0.011 |
| Exp 10 | 속도·크기·잡음 증강 ×4 | 0.983 ± 0.024 | 0.783 ± 0.011 |
| Exp 11a | 학습 영상 추가 + 단어 영상 이어 붙이기 | 0.872 ± 0.018 | 0.707 ± 0.012 |
| **Exp 11** | **학습 영상 추가 (문장 영상만, 최종)** | **1.000 ± 0.000** | **0.799 ± 0.010** |
| Exp 12 | 동작 5개(잘·있다·부탁·만나다·반갑다) 단위 학습 + 순서 조합 | 1.000 ± 0.000 | 0.800 ± 0.001 * |

\* Exp 12의 클립 정확도는 동작 5클래스 기준. Exp 1–10은 20구간, Exp 11–12는 23구간(구간 2개 수정 포함) 데이터입니다.

![experiment progress](AI_ML_Python_Final/final_project/results/experiment_progress.png)

**주요 발견**
- 포즈 관절만으로는 찍기 수준(0.35)이었고, **손가락 좌표를 넣자 0.78**, 포즈를 빼고 **손가락만 쓰자 0.95**로 올랐습니다. 수어 문장의 차이는 손 모양에 있습니다.
- 공개 영상마다 오른손·왼손 사용이 섞여 있어(거울모드 영상, 왼손잡이) 좌우 반전 증강은 오히려 해가 됐고, 창마다 **우세손을 한쪽으로 정렬**하는 편이 나았습니다.
- 증강으로는 클립 정확도가 오르지 않았고, **수어자를 늘리자** 기존 구간까지 모두 맞혔습니다. 단어를 따로 한 영상을 이어 붙인 데이터는 실제 문장과 동작이 달라 해가 됐습니다.
- 남은 클립 오류는 대부분 hello ↔ please_regards 사이이며 문장 앞부분에 몰립니다. 두 문장이 첫 동작 '잘'을 공유하기 때문입니다.

**테스트 (직접 촬영, 최종 모델)**: 영상 3개, 각 영상에 세 문장을 이어서 촬영 (후면 카메라, 1920×1080, 30 fps). test1·test2는 정면, **test3은 대각선**에서 촬영.

| 영상 | 안녕하세요 | 만나서 반갑습니다 | 잘 부탁드립니다 | 클립 정확도 |
|---|---|---|---|---|
| test1 정면 | ✔ 0.69 | ✔ 0.80 | ✔ 0.87 | 0.80 |
| test2 정면 | ✔ 0.62 | ✔ 0.82 | ✔ 0.80 | 0.76 |
| test3 대각선 | ✔ 0.44 (nice 0.43) | ✔ 0.90 | ✔ 0.58 (nice 0.42) | 0.67 |

(숫자는 정답 클래스의 문장 확률)

- 문장 9/9 정답, 클립 0.746. 혼동 행렬: `results/test/`
- **실패 장면 1 (정면)**: 잘 부탁드립니다 앞부분('잘' 동작)을 안녕하세요로 예측합니다. 두 문장이 첫 동작 '잘'을 공유하기 때문이며, 교차검증에서 본 문제와 같습니다. 안녕하세요 앞부분은 잘 부탁드립니다로 예측하는데, '잘'뿐 아니라 동작을 시작하기 전 손을 내린 대기 자세도 포함됩니다('동작 없음' 클래스가 없어 셋 중 하나를 고름). 문장 끝까지 본 뒤 판정하면(현재 방식) 맞습니다.
- **실패 장면 2 (대각선)**: 정면과 다른 오류로, '잘' 동작을 만나서 반갑습니다로 예측합니다(잘 부탁드립니다 16.8–18.4초, 최대 92%). 안녕하세요는 0.44 vs 0.43으로 겨우 맞았습니다. 학습 데이터에 촬영 각도를 다양하게 넣지 않아, 각도가 바뀌면 손 좌표의 방향이 달라지는 것이 원인으로 추정됩니다(따로 실험해 확인하지는 않음).

![test timeline](AI_ML_Python_Final/final_project/data/output/predictions/test3_timeline.png)

**한계**: 학습 영상 21개(채널 기준 14곳), please_regards 5구간으로 데이터가 적고, 테스트도 1명·3개 영상입니다. 대각선으로 찍은 영상에서는 안녕하세요·잘 부탁드립니다의 확신도가 크게 떨어졌습니다. 교차검증은 영상 단위로 나눠서, 같은 채널의 다른 영상은 학습에 남을 수 있습니다. 창 단위 예측은 문장 앞부분에서 흔들리므로, 실시간으로 쓰려면 동작 단위 모델(Exp 12)처럼 순서를 보는 판정이 필요합니다.
