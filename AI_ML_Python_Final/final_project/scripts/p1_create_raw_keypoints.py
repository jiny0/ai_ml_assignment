# scripts/download_and_extract.py

import os
import csv
import sys
import re
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
RAW_HAND_DIR = os.path.join(ROOT, "data", "raw_hands")   # 손가락 21점 (Exp 6), raw_keypoints와 같은 폴더 구조

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
MULTI_KEYPOINT_DIR = os.path.join(ROOT, "data", "multi_keypoints")  # 여러 클래스가 이어지는 영상 (분할 전)


def new_pose_model():
    # 영상(구간)마다 새로 만든다. 하나를 계속 쓰면 smooth_landmarks/tracking 상태가
    # 이전 영상에서 다음 영상으로 넘어가 첫 프레임들이 오염된다.
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )


def youtube_id(url):
    m = re.search(r"(?:v=|shorts/|youtu\.be/)([\w-]{11})", url)
    if not m:
        raise ValueError(f"YouTube ID를 찾을 수 없음: {url}")
    return m.group(1)


def download_youtube(url, name=None):
    """영상을 data/raw_videos/{name}.mp4 로 받는다. 이미 있으면 다시 받지 않는다."""
    if name is None:
        filepath = None
    else:
        filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    if filepath and os.path.exists(filepath):
        print(f"🎬 Cached     → {filepath}")
        return filepath, name
    # 1순위: yt-dlp (유튜브 변경에 가장 빨리 대응됨). 720p 이하 mp4로 받는다.
    if name is not None:
        try:
            import yt_dlp
            opts = {
                "format": "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]/b[ext=mp4]/best",
                "outtmpl": filepath,
                "quiet": True,
                "no_warnings": True,
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            if os.path.exists(filepath):
                print(f"🎬 Downloaded → {filepath} (yt-dlp)")
                return filepath, name
        except ImportError:
            pass
        except Exception as e:
            print(f"⚠️  yt-dlp 실패: {type(e).__name__}: {e}")

    # 2순위: pytubefix. "WEB" 클라이언트는 유튜브 플레이어가 바뀌면 서명 해독(RegexMatchError)에 실패할 수 있다.
    # 그때는 서명이 필요 없는 "ANDROID_VR" 클라이언트(360p progressive)로 다시 시도한다.
    for client in ("WEB", "ANDROID_VR"):
        try:
            yt = YouTube(url, client)
            stream = yt.streams.filter(file_extension='mp4', progressive=True) \
                .order_by('resolution').desc().first()
            if stream is not None:
                break
        except Exception as e:
            print(f"⚠️  {client} 실패: {type(e).__name__}")
    else:
        raise RuntimeError(f"다운로드 실패: {url}")
    if name is None:
        # Windows에서 파일명에 쓸 수 없는 문자(| ? : * " < > 등)를 _ 로 치환
        name = re.sub(r'[^\w\-]', '_', yt.title)
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    if os.path.exists(filepath):
        print(f"🎬 Cached     → {filepath}")
        return filepath, name
    stream.download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data",
                         start_sec=None, end_sec=None, mirror=False):
    """
    start_sec ~ end_sec 구간만 추출한다 (None이면 처음/끝).
    mirror=True 이면 프레임을 좌우 반전한 뒤 추출한다.
      → 거울모드로 올라온 영상을 실제 수어자의 시점(오른손/왼손)으로 되돌리기 위함.
    """
    os.makedirs(dir_path, exist_ok=True)
    pose_model = new_pose_model()
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = 0 if start_sec is None else int(round(start_sec * fps))
    last = total_frames if end_sec is None else min(total_frames, int(round(end_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    pose_rows = []
    frame_idx = 0          # 구간 안에서의 프레임 번호 (0부터)
    missed = 0
    for _ in range(first, last):
        ret, frame = cap.read()
        if not ret:
            break
        if mirror:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
        else:
            missed += 1
        frame_idx += 1
    cap.release()
    pose_model.close()

    df = pd.DataFrame(pose_rows)
    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}  "
          f"({frame_idx} frames, {fps:.1f} fps, pose 미검출 {missed})")
    return frame_idx, fps, missed


mp_hands = mp.solutions.hands


def extract_hand_keypoints(video_path, out_path, start_sec=None, end_sec=None, mirror=False):
    """
    MediaPipe Hands로 손가락 21점을 추출한다 (Experiment 6).
    BlazePose는 손을 4점(손목·엄지·검지·새끼 끝)으로만 표현해 손 모양을 구분할 수 없다.

    저장: {out_path}  →  hands: (T, 2, 21, 3)  [0 = 왼손, 1 = 오른손]  (미검출은 NaN)
          좌표는 hand world landmarks (미터, 손 중심 기준) → 손 모양만 담김
    왼손/오른손은 Hands의 handedness 대신, 같은 프레임 BlazePose 손목(15=왼, 16=오른)과
    이미지상 거리가 가까운 쪽으로 정한다 (거울모드 반전 영상에서도 일관되게).
    프레임 번호는 extract_3d_keypoints와 같다 (구간 시작 = 0).
    """
    pose_model = new_pose_model()
    hand_model = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                model_complexity=1, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = 0 if start_sec is None else int(round(start_sec * fps))
    last = total_frames if end_sec is None else min(total_frames, int(round(end_sec * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    frames = []
    for _ in range(first, last):
        ret, frame = cap.read()
        if not ret:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hands = np.full((2, 21, 3), np.nan, dtype=np.float32)
        hres = hand_model.process(rgb)
        pres = pose_model.process(rgb)
        if hres.multi_hand_world_landmarks:
            if pres.pose_landmarks:
                wl = pres.pose_landmarks.landmark
                wrists = np.array([[wl[15].x, wl[15].y], [wl[16].x, wl[16].y]])
            else:
                wrists = None
            for img_lm, world_lm, hd in zip(hres.multi_hand_landmarks,
                                            hres.multi_hand_world_landmarks,
                                            hres.multi_handedness):
                if wrists is not None:
                    w = np.array([img_lm.landmark[0].x, img_lm.landmark[0].y])
                    side = int(np.argmin(np.linalg.norm(wrists - w, axis=1)))
                else:   # 포즈가 없으면 handedness 사용 (입력이 거울상이 아니므로 반대)
                    side = 1 if hd.classification[0].label == "Left" else 0
                hands[side] = [[lm.x, -lm.y, lm.z] for lm in world_lm.landmark]
        frames.append(hands)
    cap.release()
    pose_model.close()
    hand_model.close()

    H = np.stack(frames) if frames else np.zeros((0, 2, 21, 3), np.float32)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, hands=H)
    det = (~np.isnan(H[:, :, 0, 0])).mean(0) if len(H) else [0, 0]
    print(f"✋ Saved hands → {out_path}  ({len(H)} frames, 검출률 왼 {det[0]:.2f} / 오 {det[1]:.2f})")
    return det


# ---------------------------------------------------------------------------
# Final Project 수어 데이터 (학습·검증용)
#   (클래스, URL, 시작초, 끝초, 거울모드 여부)
#   끝초가 None 이면 영상 끝까지. 출처와 선정 기준은 data/video_sources.md 참고.
#   클래스 폴더: data/raw_keypoints/{클래스}/{클래스}_{YouTubeID}.npz
# ---------------------------------------------------------------------------
SIGN_SOURCES = [
    # hello — 안녕하세요
    ("hello", "https://www.youtube.com/shorts/yiRfYfW71W8", 11, 13, False),   # 12/12 수정 (이전 10–12: '있다'가 잘림)
    ("hello", "https://www.youtube.com/shorts/DNJkQaRTuwA", 25, 29, False),
    ("hello", "https://www.youtube.com/watch?v=6J5oNZ131ds", 4, 9, False),
    ("hello", "https://www.youtube.com/watch?v=LgJSXsn-agI", 27, 30, False),
    ("hello", "https://www.youtube.com/shorts/pLxvxWVDM4I", 28, 34, True),
    ("hello", "https://www.youtube.com/shorts/cEw1osyQ-Ek", 4, 8, True),
    # nice_to_meet_you — 만나서 반갑습니다
    ("nice_to_meet_you", "https://www.youtube.com/shorts/dEIVBu6DxCg", 0, 2, True),
    ("nice_to_meet_you", "https://www.youtube.com/shorts/NF3lDJnONTs", 7, 9, False),   # 12/12 수정 (이전 6–9)
    ("nice_to_meet_you", "https://www.youtube.com/shorts/LVJnz2YPhp8", 3, 7, False),
    ("nice_to_meet_you", "https://www.youtube.com/shorts/8V8QfK9R8Lo", 3, 6, False),
    ("nice_to_meet_you", "https://www.youtube.com/shorts/CaBt4EoDFAQ", 32, 35, False),
    # please_regards — 잘 부탁드립니다
    ("please_regards", "https://www.youtube.com/shorts/cquUC-P1QGw", 0, 2, True),
    ("please_regards", "https://www.youtube.com/shorts/GcUPuwVRdFw", 0, 4, True),
    ("please_regards", "https://www.youtube.com/watch?v=XqKKCc5dAwU", 68, 72, False),
    ("please_regards", "https://www.youtube.com/watch?v=RTeFbt5GSUE", 0, None, False),
    ("please_regards", "https://www.youtube.com/shorts/O05D174FUjw", 0, 3, False),
    # '안녕하세요 + 만나서 반갑습니다'가 이어지는 영상 → 경계에서 나눠 두 클래스에 사용
    #   경계: 손목 속도가 가장 느려지고 손이 내려가는 지점 + 프레임 캡처로 확인
    #   (data/output/multi_split/ 의 *_motion.png, *_frames.jpg)
    ("hello", "https://www.youtube.com/shorts/0I1M-_U3vXo", 0.8, 2.4, False),
    ("nice_to_meet_you", "https://www.youtube.com/shorts/0I1M-_U3vXo", 2.4, 5.0, False),
    ("hello", "https://www.youtube.com/shorts/9Y4g6gCG-pQ", 1.0, 3.8, True),             # 얼굴 잘림
    ("nice_to_meet_you", "https://www.youtube.com/shorts/9Y4g6gCG-pQ", 3.8, 7.0, True),  # 얼굴 잘림
    # --- 2차 추가 (2026-12-12, Exp 11) ---
    ("hello", "https://youtu.be/jPhoodbbESA", 23, 26, False),
    ("hello", "https://www.youtube.com/watch?v=y-67IHh-hbo", 3, 6, False),             # 국립국어원 60초 수어
    ("nice_to_meet_you", "https://www.youtube.com/watch?v=nPsvVnSWOdI", 4, 8, False),  # 국립국어원 60초 수어
]

# 단어 영상을 이어 붙여 문장 하나로 만드는 구간 (2차 추가, Exp 11)
#   '잘 부탁드립니다' = '잘' + '부탁'. 단어만 따로 나온 영상은 같은 사람의 '잘'과 '부탁'을
#   순서대로 이어 붙인다. '잘'만 있는 구간에 please_regards 라벨을 붙이면
#   '잘 = 잘 부탁드립니다'로 배워 hello와의 혼동(공유 동작 '잘')이 커지기 때문.
#   (클래스, 파일 이름에 쓸 ID, [(URL, 시작초, 끝초, 거울모드), ...])
#   ⚠ Exp 11a 결과: 이어 붙인 구간은 교차검증에서 대부분 hello로 틀리고(새 구간 0.61),
#     빼면 문장 단위 1.000. 단어를 따로 한 영상은 문장으로 이어서 한 동작과 분포가 달라서다
#     (단어 사이에 손을 내렸다 올림, 속도·크기 다름). → 학습에 쓰지 않고
#     data/composed_keypoints/ 에 따로 저장한다 (`--composed` 로만 추출, 기록용).
COMPOSED_DIR = os.path.join(ROOT, "data", "composed_keypoints")
COMPOSED_SOURCES = [
    ("please_regards", "5CCkuZlG94Q", [
        ("https://www.youtube.com/shorts/5CCkuZlG94Q", 12, 14, False),   # 잘
        ("https://www.youtube.com/shorts/5CCkuZlG94Q", 21, 23, False),   # 부탁
    ]),
    ("please_regards", "wxstzneKCqU+xKEq3Z0nsvU", [                     # 주넌쌤 단어 영상
        ("https://www.youtube.com/shorts/wxstzneKCqU", 7, 8, False),     # 잘
        ("https://www.youtube.com/shorts/xKEq3Z0nsvU", 7, 9, False),     # 부탁
    ]),
    ("please_regards", "jPhoodbbESA", [                                  # '부탁'만 (짝이 되는 '잘' 없음)
        ("https://youtu.be/jPhoodbbESA", 109, 111, True),
    ]),
]


def extract_composed(cls, cid, parts):
    """여러 단어 구간의 포즈·손가락을 순서대로 이어 붙여 클래스 폴더에 저장한다."""
    pose_rows, hands, offset = [], [], 0
    tmp_dir = os.path.join(ROOT, "data", "tmp_parts")
    for i, (url, s, e, mirror) in enumerate(parts):
        vid = youtube_id(url)
        video_path, _ = download_youtube(url, name=vid)
        n, _, _ = extract_3d_keypoints(video_path, tmp_dir, f"part{i}",
                                       start_sec=s, end_sec=e, mirror=mirror)
        d = np.load(os.path.join(tmp_dir, f"part{i}.npz"), allow_pickle=True)["data"]
        if len(d):
            d = d.copy()
            d[:, 0] = d[:, 0].astype(int) + offset
            pose_rows.append(d)
        hp = os.path.join(tmp_dir, f"part{i}_hands.npz")
        extract_hand_keypoints(video_path, hp, start_sec=s, end_sec=e, mirror=mirror)
        hands.append(np.load(hp)["hands"])
        offset += n
    name = f"{cls}_{cid}"
    out_dir = os.path.join(COMPOSED_DIR, cls)
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, f"{name}.npz"), data=np.concatenate(pose_rows))
    H = np.concatenate(hands)
    np.savez(os.path.join(out_dir, f"{name}_hands.npz"), hands=H)
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    det = (~np.isnan(H[:, :, 0, 0])).mean(0)
    print(f"🧩 Composed {name}: {len(parts)} parts, {offset} frames, "
          f"손 검출률 왼 {det[0]:.2f} / 오 {det[1]:.2f}")
    return offset, det

# 두 문장이 이어지는 영상 전체 (경계 찾기·연속 예측 시각화용, 학습에는 쓰지 않음)
#   → data/multi_keypoints/multi_{YouTubeID}.npz
MULTI_SOURCES = [
    ("https://www.youtube.com/shorts/9Y4g6gCG-pQ", 0, 7, True),
    ("https://www.youtube.com/shorts/0I1M-_U3vXo", 0, 5, False),
]


# ---------------------------------------------------------------------------
# Exp 12: 부분 동작(단어) 경계 후보
#   세 문장은 모두 두 동작으로 이루어진다 (안녕하세요 = 잘 + 있다, 잘 부탁드립니다 = 잘 + 부탁,
#   만나서 반갑습니다 = 만나다 + 반갑다). 구간마다 경계 하나를 정하면 동작 단위 라벨이 된다.
#   후보: 구간 25~75% 안에서 두 손목 속도(포즈 world 좌표, 0.2초 이동평균)가 가장 느린 시점.
#   → data/output/unit_split/{클래스}_{영상ID}.jpg (속도 그래프 + 0.25초 간격 캡처)
#   → data/unit_boundaries.csv (사람이 확인·수정하는 최종 경계표)
# ---------------------------------------------------------------------------
UNITS = {"hello": ("잘", "있다"), "nice_to_meet_you": ("만나다", "반갑다"),
         "please_regards": ("잘", "부탁")}
UNIT_SPLIT_DIR = os.path.join(ROOT, "data", "output", "unit_split")
BOUNDARY_CSV = os.path.join(ROOT, "data", "unit_boundaries.csv")


def wrist_speed(pose_path, fps):
    d = np.load(pose_path, allow_pickle=True)["data"]
    T = int(d[:, 0].max()) + 1
    xyz = np.full((T, 33, 3), np.nan)
    xyz[d[:, 0].astype(int), d[:, 1].astype(int)] = d[:, 2:5]
    w = xyz[:, [15, 16]]
    v = np.linalg.norm(np.diff(w, axis=0), axis=2).sum(1) * fps        # m/s
    v = np.concatenate([[v[0]], v])
    k = max(1, int(round(0.2 * fps)))
    v = np.convolve(np.nan_to_num(v), np.ones(k) / k, mode="same")
    return v


def propose_boundaries():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    os.makedirs(UNIT_SPLIT_DIR, exist_ok=True)
    # 사람이 확인한 경계(confirmed=y)는 구간 시작이 같으면 그대로 유지한다
    kept = {}
    if os.path.exists(BOUNDARY_CSV):
        with open(BOUNDARY_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["confirmed"] == "y":
                    kept[(r["class"], r["video"], float(r["start"]))] = float(r["boundary"])
    rows = []
    for cls, url, s, e, mirror in SIGN_SOURCES:
        vid = youtube_id(url)
        video_path = os.path.join(RAW_VIDEO_DIR, f"{vid}.mp4")
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        v = wrist_speed(os.path.join(RAW_KEYPOINT_DIR, cls, f"{cls}_{vid}.npz"), fps)
        t = s + np.arange(len(v)) / fps
        lo, hi = int(len(v) * 0.25), int(len(v) * 0.75)
        b = lo + int(np.argmin(v[lo:hi]))
        bt = round(float(t[b]), 2)
        confirmed = (cls, vid, float(s)) in kept
        if confirmed:
            bt = kept[(cls, vid, float(s))]
        rows.append({"class": cls, "video": vid, "source": "sentence", "start": s,
                     "end": round(float(t[-1]), 2), "fps": round(fps, 3), "boundary": bt,
                     "unit1": UNITS[cls][0], "unit2": UNITS[cls][1],
                     "confirmed": "y" if confirmed else ""})
        # 캡처 (0.25초 간격)
        times = np.arange(s, t[-1] + 1e-6, 0.25)
        thumbs = []
        for tt in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, tt * 1000)
            ok, fr = cap.read()
            if not ok:
                continue
            if mirror:
                fr = cv2.flip(fr, 1)
            h = 200
            fr = cv2.resize(fr, (int(fr.shape[1] * h / fr.shape[0]), h))
            thumbs.append((tt, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
        cap.release()
        cols = 8
        nrow = (len(thumbs) + cols - 1) // cols
        fig = plt.figure(figsize=(16, 2.6 + 2.2 * nrow))
        gs = fig.add_gridspec(1 + nrow, cols, height_ratios=[1.3] + [1] * nrow)
        ax = fig.add_subplot(gs[0, :])
        ax.plot(t, v, color="#257de0", lw=2)
        ax.axvline(bt, color="#e0402f", lw=2)
        ax.axvspan(t[lo], t[hi - 1], color="#999999", alpha=0.12)
        ax.text(bt, ax.get_ylim()[1] * 0.92, f" {'확인' if confirmed else '후보'} {bt:.2f}초",
                color="#e0402f", fontsize=11)
        ax.set_title(f"{cls} {vid}  ({UNITS[cls][0]} → {UNITS[cls][1]})  구간 {s}–{t[-1]:.2f}초"
                     f"{'  [거울모드 반전]' if mirror else ''}", loc="left")
        ax.set_xlabel("원본 영상 시간 (초)")
        ax.set_ylabel("손목 속도 (m/s)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for i, (tt, im) in enumerate(thumbs):
            a = fig.add_subplot(gs[1 + i // cols, i % cols])
            a.imshow(im)
            a.set_xticks([]); a.set_yticks([])
            near = abs(tt - bt) < 0.125
            for sp in a.spines.values():
                sp.set_color("#e0402f" if near else "#cccccc"); sp.set_linewidth(4 if near else 1)
            a.set_title(f"{tt:.2f}초", fontsize=9, color="#e0402f" if near else "black")
        fig.tight_layout()
        fig.savefig(os.path.join(UNIT_SPLIT_DIR, f"{cls}_{vid}.jpg"), dpi=80)
        plt.close(fig)
        print(f"{cls:17s} {vid:12s} {s}–{t[-1]:.2f}s  경계 {'확인' if confirmed else '후보'} {bt:.2f}s")
    # 단어 영상을 이어 붙인 구간 (data/composed_keypoints): 경계 = 첫 단어 구간 길이 (이어 붙인 시간축)
    for cls, cid, parts in COMPOSED_SOURCES:
        first = parts[0][2] - parts[0][1] if len(parts) > 1 else 0
        total = sum(e - s for _, s, e, _ in parts)
        rows.append({"class": cls, "video": cid, "source": "composed", "start": 0, "end": total,
                     "fps": 30.0, "boundary": first, "unit1": UNITS[cls][0],
                     "unit2": UNITS[cls][1], "confirmed": "auto"})
    with open(BOUNDARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"saved → {BOUNDARY_CSV}, {UNIT_SPLIT_DIR}")


def main(hands_only=False, skip_existing=False, composed=False):
    # Assignment 3에서 쓰던 방식 (영상 전체 추출):
    #   video_path, name = download_youtube(url)
    #   extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
    log, hand_log = [], []
    for cls, url, s, e, mirror in SIGN_SOURCES:
        vid = youtube_id(url)
        if skip_existing and os.path.exists(os.path.join(RAW_KEYPOINT_DIR, cls, f"{cls}_{vid}.npz")) \
                and os.path.exists(os.path.join(RAW_HAND_DIR, cls, f"{cls}_{vid}.npz")):
            continue
        try:
            video_path, _ = download_youtube(url, name=vid)
        except Exception as ex:
            print(f"❌ 건너뜀 {cls}/{vid}: {type(ex).__name__}")
            log.append((cls, vid, "다운로드 실패", "-", "-"))
            continue
        if not hands_only:
            n, fps, missed = extract_3d_keypoints(
                video_path, os.path.join(RAW_KEYPOINT_DIR, cls), f"{cls}_{vid}",
                start_sec=s, end_sec=e, mirror=mirror)
            log.append((cls, vid, n, fps, missed))
        det = extract_hand_keypoints(
            video_path, os.path.join(RAW_HAND_DIR, cls, f"{cls}_{vid}.npz"),
            start_sec=s, end_sec=e, mirror=mirror)
        hand_log.append((cls, vid, round(float(det[0]), 2), round(float(det[1]), 2)))

    for cls, cid, parts in (COMPOSED_SOURCES if composed else []):
        name = f"{cls}_{cid}"
        if skip_existing and os.path.exists(os.path.join(COMPOSED_DIR, cls, f"{name}.npz")):
            continue
        n, det = extract_composed(cls, cid, parts)
        log.append((cls, cid, n, "-", "-"))
        hand_log.append((cls, cid, round(float(det[0]), 2), round(float(det[1]), 2)))

    for url, s, e, mirror in ([] if (hands_only or skip_existing) else MULTI_SOURCES):
        vid = youtube_id(url)
        try:
            video_path, _ = download_youtube(url, name=vid)
        except Exception as ex:
            print(f"❌ 건너뜀 multi/{vid}: {type(ex).__name__}")
            log.append(("multi", vid, "다운로드 실패", "-", "-"))
            continue
        n, fps, missed = extract_3d_keypoints(
            video_path, MULTI_KEYPOINT_DIR, f"multi_{vid}",
            start_sec=s, end_sec=e, mirror=mirror)
        log.append(("multi", vid, n, fps, missed))

    print("\n클래스 | 영상 | 프레임 | fps | pose 미검출")
    for row in log:
        print(" | ".join(str(round(v, 1)) if isinstance(v, float) else str(v) for v in row))


    print("\n클래스 | 영상 | 손 검출률 왼 | 오")
    for row in hand_log:
        print(" | ".join(str(v) for v in row))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands-only", action="store_true",
                        help="포즈는 다시 뽑지 않고 손가락 21점만 추출 (Exp 6)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="이미 추출한 구간은 건너뛰고 새로 추가한 것만 추출")
    parser.add_argument("--composed", action="store_true",
                        help="단어 영상 이어 붙이기 구간도 추출 (Exp 11a 기록용, 학습에는 안 씀)")
    parser.add_argument("--boundaries", action="store_true",
                        help="Exp 12: 구간마다 부분 동작 경계 후보 그림과 표를 만든다")
    a = parser.parse_args()
    if a.boundaries:
        propose_boundaries()
    else:
        main(a.hands_only, a.skip_existing, a.composed)
