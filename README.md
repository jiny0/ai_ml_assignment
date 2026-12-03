# AI/ML Final Project: 3D Motion Data & Action Recognition

YouTube 영상에서 MediaPipe BlazePose로 3D 관절 데이터를 추출하고, 후처리로 품질을 높인 뒤 Unity에서 시각화합니다.
같은 파이프라인으로 수어(Korean Sign Language) 동작을 분류하는 MLP를 학습하는 것이 기말 프로젝트의 목표입니다.

```
영상 (YouTube) → BlazePose 3D 키포인트 → 후처리 → 30프레임 클립 → MLP → 동작 클래스 → Unity 재생
```

## Repository Structure

```
ai_ml_assignment/
├── README.md
├── requirements.txt
├── AI_ML_Python_Final/final_project/
│   ├── environment.yml                     # conda 환경 (선택)
│   ├── scripts/
│   │   ├── p1_create_raw_keypoints.py      # YouTube 다운로드 + BlazePose 3D 키포인트 추출
│   │   ├── p1_2_post_processing.py         # 제공된 높이 보정 + [BONUS] 추가 후처리, 지표·그래프
│   │   ├── p2_create_dataset.py            # 30프레임 클립 데이터셋 생성 (영상 단위 train/val 분할)
│   │   ├── p3_train_mlp.py                 # MLP 학습 → checkpoints/best_mlp.pth
│   │   └── p4_predict.py                   # 테스트 영상 분류 + Unity용 CSV 출력
│   ├── utils/viser_test.py                 # 브라우저 3D 스켈레톤 뷰어 (viser)
│   └── data/
│       ├── raw_keypoints/                  # *.npz  (frame, landmark, x, y, z, visibility), 학습 시 클래스별 폴더
│       ├── test_keypoints/                 # 테스트(직접 촬영) 영상의 키포인트
│       ├── processed/                      # *_raw.npy, *_target.npy, *_bonus.npy (T, 33, 3) + Unity CSV
│       └── output/                         # 비교 그래프, bonus_metrics.csv, 예측 결과 CSV
└── AI_ML_Unity_Final/UnityProject/         # Unity 6 (6000.0.57f1) 시각화 프로젝트
```

## 1. Installation

**Python 3.10** (conda 환경 `ai_ml_final`에서 테스트)

```bash
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

> `AI_ML_Python_Final/final_project/environment.yml`로 같은 환경을 만들 수도 있습니다: `conda env create -f AI_ML_Python_Final/final_project/environment.yml`
> (environment.yml에는 PyTorch가 없으므로 학습 전에 `pip install torch==2.8.0 torchvision==0.23.0`을 추가로 실행하세요.)

이후 모든 명령은 Python 프로젝트 폴더에서 실행합니다.

```bash
cd AI_ML_Python_Final/final_project
```

## 2. Data Acquisition & Post-Processing (Assignment 3)

**① 3D 키포인트 추출**: `scripts/p1_create_raw_keypoints.py`의 `url_list`에 YouTube 주소를 넣고 실행합니다.

```bash
python scripts/p1_create_raw_keypoints.py
```

- 영상은 `data/raw_videos/`, 키포인트는 `data/raw_keypoints/{영상이름}.npz`에 저장됩니다.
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

## 3. Training (Final Project)

`p1_create_raw_keypoints.py`로 추출한 `*.npz`를 `data/raw_keypoints/` 아래 클래스별 폴더로 옮깁니다(후처리된 `*.npy`도 가능). 폴더 이름이 클래스 이름이 됩니다.

```
data/raw_keypoints/
├── hello/    *.npz   (클래스당 영상 2개 이상, 계획은 5개 이상)
├── thanks/   *.npz
└── love/     *.npz
```

```bash
python scripts/p2_create_dataset.py   # → data/dataset/X_train.npy, y_train.npy, X_val.npy, y_val.npy, labels.json
python scripts/p3_train_mlp.py        # → checkpoints/best_mlp.pth
```

- 클립: 30프레임 × 33관절 × 3좌표, stride 15
- 학습/검증은 **영상 단위**로 분할 (같은 영상의 클립이 양쪽에 섞이지 않음)
- `p3_train_mlp.py`는 클래스 3개 기준(`num_classes=3`)입니다. 클래스 수를 바꾸면 이 값도 함께 바꿉니다.

## 4. Demo

**분류 실행**: 테스트 영상의 키포인트를 `data/test_keypoints/` 아래에 두고, `scripts/p4_predict.py`의 `INPUT_PATH`를 그 파일로 바꾼 뒤 실행합니다.

```bash
python scripts/p4_predict.py
```

클래스별 확률과 예측 결과를 출력하고, 예측 라벨이 붙은 Unity용 CSV를 `data/output/{입력파일이름}_{예측클래스}.csv`로 저장합니다.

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

### Final Project: 수어 분류 (진행 중)

- 클래스: 안녕하세요 / 감사합니다 / 사랑합니다 (한국수어)
- 학습 데이터: 국립국어원 한국수어사전·YouTube 수어 영상, 클래스당 5개 이상 (모두 다른 사람)
- 테스트 데이터: 직접 촬영한 영상만 사용 (학습 데이터와 사람·장소·카메라가 다름)
- 결과: 학습 후 추가 예정
