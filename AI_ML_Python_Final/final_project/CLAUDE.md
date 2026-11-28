# CLAUDE.md — Assignment 3: 3D Motion Data Post-Processing

## 과제 개요
- **마감: 2026-11-30(월) 23:59 (KST)**
- 제출물: Python 코드(GitHub 권장) + PPT 보고서 (본문 최대 4장)
- 단계: ① 데이터 획득 → ② 문제점 시각화/파악 → ③ 제공된 후처리 적용 → ④ 전후 비교·분석
- 보너스: 추가 후처리(스무딩 등), Unity 등으로 시각화 개선
- PPT 템플릿 구성(본문): 슬라이드2 획득&문제파악 / 3 후처리(+보너스) / 4·5 결과&평가(+Unity)
  - ⚠️ 템플릿 표지에 "Assignment 02"라고 되어 있음 → 03으로 수정 필요

## 환경
- OS: Windows, conda 환경 `ai_ml_final` (`environment.yml`, Python 3.10, mediapipe 0.10.21)
- 항상 프로젝트 루트에서 실행:
  ```
  cd "C:\Users\ohjy2\Desktop\AI_ML_UnityProject (2)\AI_ML_Python_Final\final_project"
  conda activate ai_ml_final
  ```
- 경로에 한글 금지 (OpenCV VideoCapture가 한글 경로에서 실패할 수 있어 이미 영문 경로로 옮김)
- TensorFlow/MediaPipe 경고(oneDNN, deprecated, Feedback manager, NORM_RECT)는 무시해도 됨

## 폴더 구조
```
scripts/p1_create_raw_keypoints.py   # 유튜브 다운로드 + BlazePose world landmarks 추출 → data/raw_keypoints/*.npz
scripts/p1_2_post_processing.py      # 제공된 후처리(높이 보정) → data/processed/
utils/viser_test.py                  # PoseViser: play_sequence(seq), play_two_sequences(raw, refined)
data/raw_videos/                     # mp4
data/raw_keypoints/                  # npz: data=(N,6) [frame, landmark, x, y, z, visibility]
data/processed/                      # *_raw.npy, *_target.npy (T,33,3), *_target.csv (Unity용)
```
- p2~p4, ex2_mnist.py 는 이번 과제와 무관 (기말 프로젝트 후속 단계)

## 데이터 특성 (중요)
- `pose_world_landmarks` 사용 → 단위 m, **원점 = 골반(엉덩이 중심)**, y는 위가 +(코드에서 -lm.y로 뒤집음)
- 전역 이동(root translation) 정보 없음 → 걷기/점프해도 골반은 항상 원점
- BlazePose 인덱스: 23/24 엉덩이, 25/26 무릎, 27/28 발목, 29/30 뒤꿈치, 31/32 발끝
- 검출 실패 프레임은 저장 안 됨 (현재 3개 영상은 전 프레임 검출됨)

## 진행 상황
- [x] ① 추출 완료 (3개 영상)
  | 파일 base | 프레임 |
  |---|---|
  | `Bodyweight_Squats` | 254/254 |
  | `DUMBBELL_LUNGES_(PROPER_FORM)` | 310/310 |
  | `Jumping_Jack` | 316/316 |
- [x] ③ 제공된 후처리 적용 완료 → `data/processed/` 에 9개 파일 생성
  - (viser가 없는 환경에서 원본 함수 `load_raw_keypoints`, `create_height_corrected_target`, `export_unity_csv`를 그대로 호출해 생성)
- [ ] ② 문제점 시각화 그림 (viser 캡처 + 그래프)
- [ ] ④ 전후 비교 그래프 및 분석
- [x] 보너스: 추가 후처리 (2026-11-28)
  - ⚠️ 사용자 요청(2026-11-29): 새 코드 파일 만들지 말 것 → 보너스 코드는 모두 `scripts/p1_2_post_processing.py` 안에 `[BONUS]` 표시로 추가 (p1_4, p1_5 삭제됨)
    - 실행: `python scripts/p1_2_post_processing.py` (옵션 `--no-bonus`, `--no-foot-lock`, `--cutoff 6`, `--no-vis`)
    - fps는 `data/raw_videos/*.mp4`에서 자동으로 읽음
  - 현재 데이터(2026-11-29): Yeonjun_sticky_challenge 1개 (611프레임, 30fps) → 지터 5.47→2.55, 뼈 std 2.48→0.17cm, clamp 눌림 201→0, 발 미끄러짐 0.85→0.08
  - (아래는 이전 3개 영상 기준 기록)
  - 출력: `data/processed/*_bonus.npy/.csv`, `data/output/bonus_metrics.csv`
    - 순서: 이상치 보간(MAD) → Butterworth 6Hz filtfilt → 뼈 길이 median 고정(좌우 대칭) → 발 27~32 전체 기준 바닥(clamp 없음) → 접지 발 고정(root x,z 추정)
    - 순서 비교 실험: 스무딩→뼈→바닥이 침투 0 + 뼈 std 최소라 채택. 바닥 보정에서 기준 관절이 바뀔 때 지터 소폭 증가(Lunges 0.66→0.93)는 트레이드오프
  - 그래프: `data/output/*_bonus_compare.png`, `bonus_metrics_summary.png`
  - 결과: 지터 Squats 0.90→0.41, Lunges 1.56→0.97, JJ 6.37→4.26 / 뼈 std 1.3~2.1→0.05~0.27cm / clamp 눌림 93·37→0 / 발 미끄러짐 0.51→0.16, 0.71→0.06, 0.31→0.10 cm/frame
  - 참고: 제공 후처리(target)는 오히려 지터를 증가시킴 (프레임별 바닥 재설정 때문)
  - Jumping Jack fps는 23.976 (다른 영상은 30)
- [ ] PPT 4장 작성
- [ ] GitHub 업로드

## 지금까지 발견한 내용 (보고서에 활용)
### 원본(raw) 문제
- 발이 바닥에 고정되지 않음: 골반 원점 기준이라 발 y가 크게 변함
  - Squats 발 y -0.85~-0.34 m (≈50cm 변동), Lunges -0.84~-0.48, Jumping Jack -0.88~-0.61
  - viser에서 보면 하반신이 바닥 격자 아래로 내려감
- 지터: 프레임당 평균 관절 이동 Squats 0.9cm, Lunges 1.3cm, Jumping Jack 5.2cm
- 전역 이동 없음 → 점프 높이 정보가 원래부터 없음

### 제공된 후처리(높이 보정) 결과
- 프레임마다 min(발끝31, 발끝32)의 y를 바닥(0)으로 맞추고, 0 미만은 clamp
- 효과: 발이 y=0에 고정되고 대신 골반이 오르내림 (Squats 골반 0.34~0.85 m, 51cm 변동) → 실제 스쿼트에 부합
- 한계:
  1. 기준이 발끝뿐 → 뒤꿈치/발목이 2~5cm 바닥 아래로 내려가 0으로 눌림
     (Squats: 30번 93회, Lunges: 27번 7회 + 29번 30회)
  2. 프레임별 바닥 재설정 → 점프 공중 구간에도 발이 땅에 붙음 (Jumping Jack)
  3. 지터는 전혀 줄지 않음
  4. 코드 주석은 "모든 프레임 최소값"이지만 실제 구현은 프레임별

## 다음 할 일 (제안)
1. 비교 그래프 스크립트 작성 (예: `scripts/p1_3_compare.py`, matplotlib, 결과는 `data/output/` 등에 png)
   - 발/골반 y 시계열 (raw vs target)
   - 관절 속도/가속도(지터) 비교
   - 뼈 길이 프레임별 변동 (std)
2. 보너스 후처리 (예: `scripts/p1_4_bonus_post_processing.py`)
   - 시간축 스무딩: Savitzky-Golay / Butterworth low-pass / One Euro filter (scipy 사용 가능)
   - 바닥 기준에 뒤꿈치·발목(27~32) 포함 → clamp 왜곡 제거
   - 시퀀스 전체 기준 바닥(전역 최저값 또는 접지 프레임 기반) → 점프 보존 시도
   - 뼈 길이 고정(평균 길이로 재투영)
   - 정량 비교: 지터(가속도 크기), 뼈 길이 std, 바닥 침투량
3. viser 나란히 비교 캡처 (사용자가 PC에서 실행):
   ```
   python -c "import numpy as np; from utils.viser_test import PoseViser; b='Bodyweight_Squats'; v=PoseViser(fps=30); v.play_two_sequences(np.load(f'data/processed/{b}_raw.npy'), np.load(f'data/processed/{b}_target.npy'))"
   ```
   - 터미널에 찍히는 실제 주소(보통 http://localhost:8080)로 접속
4. PPT 작성 (템플릿 `Assignment_3D_motiondata.pptx`, 본문 4장)

## 알려진 이슈 / 수정 이력
- pytubefix BotDetection → `pip install -U pytubefix` + `YouTube(url, "WEB")` 로 해결
- 파일명 특수문자(`|` 등)로 npz 저장 실패 → `download_youtube`에서 `re.sub(r'[^\w\-]', '_', yt.title)` 로 수정
  - 원본 백업: `scripts/p1_create_raw_keypoints.py.bak`
  - Jumping Jack은 이미 받은 mp4에서 `extract_3d_keypoints(..., 'Jumping_Jack')`로 재추출
- `p1_2_post_processing.py` 미수정 사항:
  - 끝부분 시각화가 상대경로 `./data/processed/` 사용 + 마지막 파일 하나만 재생
  - viser 서버는 `play_sequence`가 무한 루프 → Ctrl+C로 종료
