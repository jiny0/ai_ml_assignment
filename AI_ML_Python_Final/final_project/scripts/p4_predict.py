"""
p4_predict.py — 처음 보는 영상으로 수어 문장을 예측하고 데모 영상을 만든다.

최종 모델(checkpoints/final_model.pth)과 그 전처리 설정(final_config.json)을 읽어,
학습과 똑같은 과정(p1 키포인트·손가락 추출 → p2 창 자르기 → p3 특징)을 적용한다.

사용법
  # 영상 하나
  python scripts/p4_predict.py --video data/test_videos/hello/my_hello.mp4 --label hello

  # 테스트 폴더 전체 (data/test_videos/{클래스}/*.mp4) → 테스트 혼동 행렬까지
  python scripts/p4_predict.py --test-dir data/test_videos

  # 한 영상에 여러 문장 (data/test_segments.csv: video,class,start,end) → 구간마다 문장 판정
  python scripts/p4_predict.py --segments data/test_segments.csv --test-dir data/test_videos

  # 영상 없이 저장된 테스트 키포인트로 같은 결과 재현 (데모 영상은 만들지 않음)
  python scripts/p4_predict.py --segments data/test_segments.csv --from-keypoints

  # 구간 모드의 데모 영상들을 CSV 순서대로 하나로 이어 붙이기 (제출용 데모)
  python scripts/p4_predict.py --segments data/test_segments.csv --test-dir data/test_videos --concat

  옵션: --mirror (전면 카메라로 좌우 반전된 영상), --start/--end (초), --no-demo, --viser,
        --concat (구간 모드 데모를 data/output/demo/final_demo.mp4 로 이어 붙임)

출력
  data/test_keypoints/{이름}.npz, {이름}_hands.npz        추출한 키포인트
  data/test_keypoints/{이름}_meta.json                     fps·프레임 수·좌우 반전 (영상 없이 재현할 때 사용)
  data/output/predictions/{이름}_frames.csv                프레임별 클래스 확률·예측
  data/output/predictions/{이름}_timeline.png              시간에 따른 확률 그래프
  data/output/demo/{이름}_demo.mp4                         예측 라벨·확신도를 올린 데모 영상
  data/output/demo/final_demo.mp4 (--concat)               위 데모들을 이어 붙인 제출용 영상
  data/output/{이름}_{예측클래스}.csv                       Unity 재생용 포즈 CSV
  results/test/ (폴더 모드)                                테스트 혼동 행렬·지표
"""
from pathlib import Path
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import p1_create_raw_keypoints as p1   # noqa: E402  (키포인트·손가락 추출)
import p2_create_dataset as p2         # noqa: E402  (창 자르기, 손 특징 보간)
import p3_train_mlp as p3              # noqa: E402  (모델, 특징 함수)

MODEL_PATH = ROOT / "checkpoints" / "final_model.pth"
CONFIG_PATH = ROOT / "checkpoints" / "final_config.json"
TEST_KP_DIR = ROOT / "data" / "test_keypoints"
PRED_DIR = ROOT / "data" / "output" / "predictions"
DEMO_DIR = ROOT / "data" / "output" / "demo"
TEST_RESULT_DIR = ROOT / "results" / "test"
TRANSITION = "전환 구간"   # 여러 문장이 이어지는 영상에서 정답 구간 밖 (평가에서 제외)

DEMO_STRIDE = 5        # 데모용: 5프레임마다 창을 하나씩 → 프레임별 확률이 부드럽게 바뀜
KO = {"hello": "안녕하세요", "nice_to_meet_you": "만나서 반갑습니다",
      "please_regards": "잘 부탁드립니다"}
FONT_PATH = "C:/Windows/Fonts/malgunbd.ttf"


# ---------------------------------------------------------------------------
# 모델·전처리
# ---------------------------------------------------------------------------
def load_model():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    p3.MODEL_TYPE = cfg["model"]
    p3.FEATURE_FN = p3.make_feature_fn(cfg["norm"], cfg["joints"], cfg["dominant"])
    model = p3.build_model(len(cfg["class_names"]),
                           input_size=cfg["seq_length"] * cfg["num_features"],
                           num_features=cfg["num_features"])
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, cfg


def extract(video, name, mirror, start, end, with_hands):
    """학습 데이터와 같은 함수(p1)로 포즈·손가락을 추출한다."""
    TEST_KP_DIR.mkdir(parents=True, exist_ok=True)
    pose_path = TEST_KP_DIR / f"{name}.npz"
    hand_path = TEST_KP_DIR / f"{name}_hands.npz"
    p1.extract_3d_keypoints(str(video), str(TEST_KP_DIR), name,
                            start_sec=start, end_sec=end, mirror=mirror)
    if with_hands:
        p1.extract_hand_keypoints(str(video), str(hand_path),
                                  start_sec=start, end_sec=end, mirror=mirror)
    cap = cv2.VideoCapture(str(video))
    meta = {"video": Path(video).name, "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "start": start, "end": end, "mirror": mirror}
    cap.release()
    with open(TEST_KP_DIR / f"{name}_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return pose_path, hand_path


def load_meta(name):
    path = TEST_KP_DIR / f"{name}_meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. 영상으로 한 번 실행해 키포인트를 만들어 주세요.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_input(pose_path, hand_path, with_hands):
    """(T, 99 [+126]) 원본 특징과, 각 행이 구간 안 몇 번째 프레임인지 돌려준다."""
    motion = p2.load_raw_keypoints(pose_path)
    frames = np.unique(np.load(pose_path, allow_pickle=True)["data"][:, 0].astype(int))
    feats = motion.reshape(len(motion), 99)
    if with_hands:
        feats = np.concatenate(
            [feats, p2.load_hand_features(pose_path, hand_path=hand_path)], axis=1)
    return feats.astype(np.float32), frames


def make_windows(feats, seq_length, stride):
    if 0 < len(feats) < seq_length:   # p2 와 같은 방식: 짧으면 마지막 프레임 반복
        feats = np.concatenate([feats, np.repeat(feats[-1:], seq_length - len(feats), 0)])
    starts = list(range(0, len(feats) - seq_length + 1, stride))
    return np.stack([feats[s:s + seq_length] for s in starts]), np.array(starts)


def predict_video(model, cfg, feats):
    T = cfg["seq_length"]
    # 영상 판정: 학습·교차검증과 같은 stride(15)의 창 확률 평균
    Xw, _ = make_windows(feats, T, p2.STRIDE)
    clip_probs = p3.predict(model, p3.featurize(Xw))
    # 데모용 프레임별 확률: stride 5 창들을 그 창이 덮는 프레임에 평균
    Xd, starts = make_windows(feats, T, DEMO_STRIDE)
    dprobs = p3.predict(model, p3.featurize(Xd))
    n = max(len(feats), T)
    acc = np.zeros((n, dprobs.shape[1]))
    cnt = np.zeros(n)
    for s, pr in zip(starts, dprobs):
        acc[s:s + T] += pr
        cnt[s:s + T] += 1
    frame_probs = acc[:len(feats)] / np.maximum(cnt[:len(feats), None], 1)
    return clip_probs, clip_probs.mean(0), frame_probs


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------
def export_unity_csv(motion, output_path):
    """motion: (T, 33, 3) → Unity CSV (frame, landmark, x, y, z, visibility)"""
    T = len(motion)
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(T), 33),
        "landmark": np.tile(np.arange(33), T),
        "x": motion[:, :, 0].ravel(), "y": motion[:, :, 1].ravel(),
        "z": motion[:, :, 2].ravel(), "visibility": 1.0,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Unity CSV saved: {output_path}")


def to_full_frames(frame_probs, frames, n_total):
    """포즈가 잡힌 프레임의 확률을 구간 전체 프레임으로 펼친다 (빈 곳은 가장 가까운 값)."""
    full = np.zeros((n_total, frame_probs.shape[1]))
    idx = np.searchsorted(frames, np.arange(n_total)).clip(0, len(frames) - 1)
    prev = (idx - 1).clip(0)
    use_prev = np.abs(frames[prev] - np.arange(n_total)) < np.abs(frames[idx] - np.arange(n_total))
    full[:] = frame_probs[np.where(use_prev, prev, idx)]
    return full


def per_frame(label, n):
    """정답을 프레임별 리스트로: 문자열 하나면 전 프레임 같은 정답, 리스트면 그대로 (None = 전환)."""
    if label is None or isinstance(label, str):
        return [label] * n
    return list(label)


def save_frame_csv(name, full_probs, fps, class_names, label):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(full_probs, columns=[f"p_{c}" for c in class_names])
    df.insert(0, "time_sec", np.arange(len(df)) / fps)
    df.insert(0, "frame", np.arange(len(df)))
    df["pred"] = [class_names[i] for i in full_probs.argmax(1)]
    if label is not None:
        labels = per_frame(label, len(df))
        df["true"] = [l if l else "" for l in labels]
        df["correct"] = [(p == l) if l else None for p, l in zip(df["pred"], labels)]
    path = PRED_DIR / f"{name}_frames.csv"
    df.to_csv(path, index=False)
    return path


def save_timeline(name, full_probs, fps, class_names, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    colors = ["#257de0", "#f47230", "#00b894"]
    t = np.arange(len(full_probs)) / fps
    fig, ax = plt.subplots(figsize=(8, 2.8))
    for i, c in enumerate(class_names):
        ax.plot(t, full_probs[:, i], color=colors[i], lw=2, label=KO.get(c, c))
    if isinstance(label, str):
        wrong = full_probs.argmax(1) != class_names.index(label)
        ax.fill_between(t, 0, 1, where=wrong, color="#ec4647", alpha=0.12, lw=0,
                        label="틀린 구간")
        ax.set_title(f"{name}  (정답: {KO.get(label, label)})", loc="left", fontsize=10)
    elif label is not None:   # 구간별 정답: 정답 구간을 위에 띠로, 틀린 프레임을 빨갛게
        labels = per_frame(label, len(full_probs))
        pred = full_probs.argmax(1)
        wrong = np.array([l is not None and pred[i] != class_names.index(l)
                          for i, l in enumerate(labels)])
        ax.fill_between(t, 0, 1, where=wrong, color="#ec4647", alpha=0.12, lw=0,
                        label="틀린 구간")
        i = 0
        while i < len(labels):
            j = i
            while j < len(labels) and labels[j] == labels[i]:
                j += 1
            if labels[i] is not None:
                c = colors[class_names.index(labels[i])]
                ax.plot([t[i], t[j - 1]], [1.04, 1.04], color=c, lw=5, clip_on=False,
                        solid_capstyle="butt")
                ax.text((t[i] + t[j - 1]) / 2, 1.08, f"정답 {KO.get(labels[i], labels[i])}",
                        ha="center", fontsize=8, color=c)
            i = j
        ax.set_title(name, loc="left", fontsize=10, pad=22)
    else:
        ax.set_title(name, loc="left", fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_xlabel("시간 (s)")
    ax.set_ylabel("확률")
    ax.grid(color="#e5e5e5")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=9)
    fig.tight_layout()
    path = PRED_DIR / f"{name}_timeline.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def render_demo(video, name, full_probs, class_names, label, mirror, start, end):
    """원본 영상 위에 예측 라벨·확신도·클래스별 막대(·정답과 맞았는지)를 올린다."""
    from PIL import Image, ImageDraw, ImageFont
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = 0 if start is None else int(round(start * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"영상을 읽을 수 없음: {video}")
    h, w = frame.shape[:2]
    scale = 720 / max(h, w) if max(h, w) > 720 else 1.0
    W, H = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    base = int(0.30 * H) if H > W else int(0.24 * H)   # 글자 크기 기준
    # 글자가 화면 폭을 넘지 않도록 크기를 줄여 가며 맞춘다
    longest = max((KO.get(c, c) for c in class_names), key=len)
    bsize = max(18, base // 5)
    while bsize > 12 and ImageFont.truetype(FONT_PATH, bsize).getlength(
            f"예측: {longest}  100%") > W - 24:
        bsize -= 1
    big = ImageFont.truetype(FONT_PATH, bsize)
    ssize = max(12, base // 9)
    while ssize > 9 and ImageFont.truetype(FONT_PATH, ssize).getlength(longest) > W * 0.42:
        ssize -= 1
    small = ImageFont.truetype(FONT_PATH, ssize)
    label_w = int(small.getlength(longest)) + 10
    # 패널 높이 = 예측 줄 + 정답 줄 + 클래스별 막대 (가로 영상에서도 잘리지 않게 글자 크기로 계산)
    panel = 8 + big.size + 8 + (small.size + 6) + len(class_names) * (small.size + 5) + 8
    panel += panel % 2
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DEMO_DIR / f"{name}_demo.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H + panel))
    rgb = {"hello": (37, 125, 224), "nice_to_meet_you": (244, 114, 48),
           "please_regards": (0, 184, 148)}
    labels = per_frame(label, len(full_probs))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    for i in range(len(full_probs)):
        ok, frame = cap.read()
        if not ok:
            break
        if mirror:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (W, H))
        pr = full_probs[i]
        k = int(pr.argmax())
        pred = class_names[k]
        lab = labels[i]
        correct = (lab is None) or (pred == lab)
        canvas = Image.new("RGB", (W, H + panel), (25, 25, 25))
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 0))
        d = ImageDraw.Draw(canvas)
        if lab is not None:   # 정답을 알면 맞음/틀림을 테두리로 표시
            col = (0, 170, 90) if correct else (236, 70, 71)
            d.rectangle([0, 0, W - 1, H - 1], outline=col, width=max(4, W // 80))
        y0 = H + 8
        d.text((12, y0), f"예측: {KO.get(pred, pred)}  {pr[k] * 100:.0f}%",
               font=big, fill=rgb.get(pred, (255, 255, 255)))
        y = y0 + big.size + 8
        if lab is not None:
            mark = "O" if correct else "X  틀림"
            d.text((12, y), f"정답: {KO.get(lab, lab)}   {mark}", font=small,
                   fill=(200, 200, 200) if correct else (236, 70, 71))
            y += small.size + 6
        elif label is not None:   # 구간별 정답 영상의 문장 사이
            d.text((12, y), f"정답: ({TRANSITION})", font=small, fill=(150, 150, 150))
            y += small.size + 6
        bar_w = W - 24 - label_w - small.size * 3
        for j, c in enumerate(class_names):
            d.text((12, y), KO.get(c, c), font=small, fill=(220, 220, 220))
            x0 = 12 + label_w
            d.text((x0 + bar_w + 6, y), f"{pr[j] * 100:.0f}%", font=small, fill=(200, 200, 200))
            d.rounded_rectangle([x0, y + 2, x0 + bar_w, y + small.size], radius=3,
                                fill=(60, 60, 60))
            d.rounded_rectangle([x0, y + 2, x0 + max(4, int(bar_w * pr[j])), y + small.size],
                                radius=3, fill=rgb.get(c, (200, 200, 200)))
            y += small.size + 5
        writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    cap.release()
    writer.release()
    return out_path


def concat_demos(names, out_name="final_demo.mp4", card_sec=1.5):
    """구간 모드로 만든 데모 영상들을 순서대로 이어 붙인다.
    영상마다 앞에 짧은 제목 화면(테스트 영상 i/n)을 넣는다. 크기가 다르면 첫 영상에 맞춘다."""
    from PIL import Image, ImageDraw, ImageFont
    paths = [DEMO_DIR / f"{n}_demo.mp4" for n in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"데모 영상이 없음: {missing}")
    cap = cv2.VideoCapture(str(paths[0]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    out_path = DEMO_DIR / out_name
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    font = ImageFont.truetype(FONT_PATH, max(20, H // 12))
    total = 0
    for i, p in enumerate(paths, 1):
        card = Image.new("RGB", (W, H), (25, 25, 25))
        d = ImageDraw.Draw(card)
        text = f"테스트 영상 {i}/{len(paths)}"
        d.text(((W - font.getlength(text)) / 2, (H - font.size) / 2), text,
               font=font, fill=(230, 230, 230))
        card = cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR)
        for _ in range(int(card_sec * fps)):
            writer.write(card)
            total += 1
        cap = cv2.VideoCapture(str(p))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (H, W):
                frame = cv2.resize(frame, (W, H))
            writer.write(frame)
            total += 1
        cap.release()
    writer.release()
    print(f"concat → {out_path} ({total / fps:.1f}s, {len(paths)}개 영상)")
    return out_path


# ---------------------------------------------------------------------------
def run_one(model, cfg, video, label=None, mirror=False, start=None, end=None,
            demo=True, viser=False):
    video = Path(video)
    name = video.stem
    with_hands = "hands" in cfg["clips"]   # 손가락 특징을 쓰는 모델인지
    pose_path, hand_path = extract(video, name, mirror, start, end, with_hands)
    feats, frames = build_input(pose_path, hand_path, with_hands)
    clip_probs, video_probs, frame_probs = predict_video(model, cfg, feats)
    names = cfg["class_names"]
    pred = names[int(video_probs.argmax())]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    first = 0 if start is None else int(round(start * fps))
    last = total if end is None else min(total, int(round(end * fps)))
    full = to_full_frames(frame_probs, frames, last - first)

    print(f"\n[{name}] frames {len(feats)} | clips {len(clip_probs)}"
          + (f" | 정답 {label}" if label else ""))
    for c, p in zip(names, video_probs):
        print(f"  {c:17s} {p:.3f}")
    print(f"  → 예측: {pred}" + ("" if not label else ("  (맞음)" if pred == label else "  (틀림)")))

    save_frame_csv(name, full, fps, names, label)
    save_timeline(name, full, fps, names, label)
    motion = p2.load_raw_keypoints(pose_path)
    export_unity_csv(motion, ROOT / "data" / "output" / f"{name}_{pred}.csv")
    if demo:
        print(f"  demo → {render_demo(video, name, full, names, label, mirror, start, end)}")
    if viser:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(video_probs.max()),
                                  disabled=True)
        vis.play_sequence(motion)
    return {"video": name, "true": label, "pred": pred,
            "probs": dict(zip(names, video_probs.round(4).tolist())),
            "clip_preds": [names[i] for i in clip_probs.argmax(1)],
            "clip_acc": None if label is None else
            float(np.mean(clip_probs.argmax(1) == names.index(label)))}


def run_test_dir(model, cfg, test_dir, mirror, demo):
    names = cfg["class_names"]
    results = []
    for c in names:
        for v in sorted((Path(test_dir) / c).glob("*.mp4")):
            results.append(run_one(model, cfg, v, label=c, mirror=mirror, demo=demo))
    if not results:
        raise RuntimeError(f"{test_dir}/{{클래스}}/*.mp4 영상이 없습니다")
    n = len(names)
    vid_cm = p3.confusion([names.index(r["true"]) for r in results],
                          [names.index(r["pred"]) for r in results], n)
    clip_true = [names.index(r["true"]) for r in results for _ in r["clip_preds"]]
    clip_pred = [names.index(p) for r in results for p in r["clip_preds"]]
    clip_cm = p3.confusion(clip_true, clip_pred, n)
    TEST_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    p3.save_confusion_png(clip_cm, names, TEST_RESULT_DIR / "confusion_matrix_clips.png",
                          f"Test (self-filmed) | clip acc {np.trace(clip_cm) / clip_cm.sum():.3f}")
    p3.save_confusion_png(vid_cm, names, TEST_RESULT_DIR / "confusion_matrix_videos.png",
                          f"Test (self-filmed) | video acc {np.trace(vid_cm) / vid_cm.sum():.3f}")
    summary = {"video_acc": float(np.trace(vid_cm) / vid_cm.sum()),
               "clip_acc": float(np.trace(clip_cm) / clip_cm.sum()),
               "video_confusion": vid_cm.tolist(), "clip_confusion": clip_cm.tolist(),
               "videos": results}
    with open(TEST_RESULT_DIR / "test_result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nTEST video acc {summary['video_acc']:.3f} | clip acc {summary['clip_acc']:.3f}")
    print("video confusion (rows=true):", names, "\n", vid_cm)
    print("clip confusion (rows=true):\n", clip_cm)
    print(f"saved → {TEST_RESULT_DIR}")


def run_segments(model, cfg, seg_csv, test_dir, mirror, demo, from_keypoints=False,
                 concat=False):
    """한 영상에 여러 문장이 이어지는 테스트: 영상 전체를 한 번 추출하고,
    test_segments.csv 의 정답 구간마다 학습과 같은 방식(stride 15 창 확률 평균)으로 문장을 판정한다.
    데모는 영상 전체를 이어서 보여 주고, 정답 구간 밖은 '전환 구간'으로 표시한다(평가 제외).
    from_keypoints=True 이면 영상 없이 data/test_keypoints/ 의 키포인트·정보 파일만으로 판정한다
    (테스트 영상은 개인정보 때문에 저장소에 없음 → 재현용). 이때 데모 영상은 만들지 않는다."""
    names = cfg["class_names"]
    T = cfg["seq_length"]
    with_hands = "hands" in cfg["clips"]
    segs = pd.read_csv(seg_csv)
    results = []
    for video_name, rows in segs.groupby("video", sort=False):
        video = Path(test_dir) / video_name
        name = video.stem
        if from_keypoints:
            meta = load_meta(name)
            pose_path, hand_path = TEST_KP_DIR / f"{name}.npz", TEST_KP_DIR / f"{name}_hands.npz"
            mirror = meta["mirror"]
        else:
            pose_path, hand_path = extract(video, name, mirror, None, None, with_hands)
            meta = load_meta(name)
        feats, frames = build_input(pose_path, hand_path, with_hands)
        _, _, frame_probs = predict_video(model, cfg, feats)
        fps, total = meta["fps"], meta["total_frames"]
        full = to_full_frames(frame_probs, frames, total)
        labels = [None] * total
        print(f"\n[{name}] {total} frames, {fps:.1f} fps")
        for _, r in rows.iterrows():
            a, b = int(round(r["start"] * fps)), min(total, int(round(r["end"] * fps)))
            labels[a:b] = [r["class"]] * (b - a)
            m = (frames >= a) & (frames < b)          # 구간 안에서 포즈가 잡힌 프레임
            Xw, _ = make_windows(feats[m], T, p2.STRIDE)
            clip_probs = p3.predict(model, p3.featurize(Xw))
            vp = clip_probs.mean(0)
            pred = names[int(vp.argmax())]
            res = {"video": name, "segment": f"{r['start']}-{r['end']}s", "true": r["class"],
                   "pred": pred, "probs": dict(zip(names, vp.round(4).tolist())),
                   "clip_preds": [names[i] for i in clip_probs.argmax(1)],
                   "clip_acc": float(np.mean(clip_probs.argmax(1) == names.index(r["class"]))),
                   "frame_acc": float(np.mean(full[a:b].argmax(1) == names.index(r["class"])))}
            results.append(res)
            print(f"  {r['start']:>5}–{r['end']:<5}s 정답 {r['class']:17s} → 예측 {pred:17s} "
                  f"{'맞음' if pred == r['class'] else '틀림'} | 클립 {res['clip_acc']:.2f} "
                  f"| {', '.join(f'{c} {p:.2f}' for c, p in res['probs'].items())}")
        save_frame_csv(name, full, fps, names, labels)
        save_timeline(name, full, fps, names, labels)
        if demo and not from_keypoints:
            print(f"  demo → {render_demo(video, name, full, names, labels, mirror, None, None)}")
    n = len(names)
    seg_cm = p3.confusion([names.index(r["true"]) for r in results],
                          [names.index(r["pred"]) for r in results], n)
    clip_true = [names.index(r["true"]) for r in results for _ in r["clip_preds"]]
    clip_pred = [names.index(p) for r in results for p in r["clip_preds"]]
    clip_cm = p3.confusion(clip_true, clip_pred, n)
    TEST_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    p3.save_confusion_png(seg_cm, names, TEST_RESULT_DIR / "confusion_matrix_sentence.png",
                          f"Test (self-filmed) | sentence acc {np.trace(seg_cm) / seg_cm.sum():.3f}"
                          f" ({np.trace(seg_cm)}/{seg_cm.sum()})")
    p3.save_confusion_png(clip_cm, names, TEST_RESULT_DIR / "confusion_matrix_clips.png",
                          f"Test (self-filmed) | clip acc {np.trace(clip_cm) / clip_cm.sum():.3f}")
    summary = {"sentence_acc": float(np.trace(seg_cm) / seg_cm.sum()),
               "clip_acc": float(np.trace(clip_cm) / clip_cm.sum()),
               "sentence_confusion": seg_cm.tolist(), "clip_confusion": clip_cm.tolist(),
               "mirror": mirror, "segments_file": str(seg_csv), "segments": results}
    with open(TEST_RESULT_DIR / "test_result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nTEST sentence acc {summary['sentence_acc']:.3f} | clip acc {summary['clip_acc']:.3f}")
    print("clip confusion (rows=true):", names, "\n", clip_cm)
    print(f"saved → {TEST_RESULT_DIR}")
    if concat and demo and not from_keypoints:
        concat_demos([Path(v).stem for v in segs["video"].unique()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", help="예측할 영상 파일")
    parser.add_argument("--label", help="정답 클래스 (알면 데모에 맞음/틀림 표시)")
    parser.add_argument("--test-dir", help="테스트 폴더 (하위에 클래스별 폴더)")
    parser.add_argument("--mirror", action="store_true", help="좌우 반전된 영상이면 되돌려서 추출")
    parser.add_argument("--start", type=float, help="시작 초")
    parser.add_argument("--end", type=float, help="끝 초")
    parser.add_argument("--segments", help="정답 구간 CSV (video,class,start,end) — --test-dir 의 영상에 적용")
    parser.add_argument("--from-keypoints", action="store_true",
                        help="--segments 와 함께: 영상 없이 data/test_keypoints/ 로 판정 (재현용)")
    parser.add_argument("--no-demo", action="store_true", help="데모 영상 만들지 않기")
    parser.add_argument("--concat", action="store_true",
                        help="--segments 와 함께: 데모 영상들을 final_demo.mp4 로 이어 붙이기")
    parser.add_argument("--viser", action="store_true", help="viser로 3D 재생")
    args = parser.parse_args()

    model, cfg = load_model()
    if args.segments:
        run_segments(model, cfg, args.segments, args.test_dir or ROOT / "data" / "test_videos",
                     args.mirror, not args.no_demo, args.from_keypoints, args.concat)
    elif args.test_dir:
        run_test_dir(model, cfg, args.test_dir, args.mirror, not args.no_demo)
    elif args.video:
        run_one(model, cfg, args.video, args.label, args.mirror, args.start, args.end,
                demo=not args.no_demo, viser=args.viser)
    else:
        parser.error("--video 또는 --test-dir 를 지정하세요")


if __name__ == "__main__":
    main()
