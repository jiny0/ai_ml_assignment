
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def create_sequences(motion, seq_length=SEQ_LENGTH, pad_short=False):
    """
    motion: (T, 33, 3)
    return: (N, seq_length, 99)
    pad_short=True 이면 seq_length보다 짧은 구간도 마지막 프레임을 반복해
    채운 클립 1개로 만든다 (Exp 4: 긴 창에서 짧은 구간이 버려지지 않게).
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    if pad_short and 0 < len(motion) < seq_length:
        pad = np.repeat(motion[-1:], seq_length - len(motion), axis=0)
        motion = np.concatenate([motion, pad])

    sequences = []

    for start in range(0, len(motion) - seq_length + 1, STRIDE):
        clip = motion[start:start + seq_length]
        sequences.append(clip.reshape(seq_length, 99))

    return sequences


def source_id(path, class_name):
    """
    파일 이름 {클래스}_{원본영상ID} 에서 원본 영상 ID를 꺼낸다.
    한 영상을 잘라 두 클래스에 쓴 경우(예: 안녕하세요+만나서 반갑습니다)
    같은 ID가 되므로, 교차검증에서 같은 사람이 학습과 검증에 동시에 들어가지 않는다.
    """
    stem = path.stem
    prefix = class_name + "_"
    return stem[len(prefix):] if stem.startswith(prefix) else stem


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


HAND_DIR = ROOT / "data" / "raw_hands"   # p1 이 만든 손가락 21점 (Exp 6)


def load_hand_features(pose_path, class_name=None, hand_path=None):
    """
    포즈 파일과 같은 프레임의 손가락 좌표를 (T, 126) 으로 돌려준다.
    126 = 왼손 21점 xyz + 오른손 21점 xyz (hand world landmarks, 손 중심 기준 미터)
    손이 안 잡힌 프레임은 앞뒤 프레임으로 선형 보간, 구간 내내 안 잡히면 0.
    """
    if hand_path is None:
        hand_path = HAND_DIR / class_name / (pose_path.stem + ".npz")
    hands = np.load(hand_path)["hands"]  # (F, 2, 21, 3)
    data = np.load(pose_path, allow_pickle=True)["data"]
    frames = np.unique(data[:, 0].astype(int))          # 포즈가 잡힌 프레임 (load_raw_keypoints 순서)
    H = hands[frames].reshape(len(frames), -1).astype(np.float64)
    t = np.arange(len(H))
    for j in range(H.shape[1]):
        ok = ~np.isnan(H[:, j])
        if ok.all():
            continue
        H[:, j] = np.interp(t, t[ok], H[ok, j]) if ok.any() else 0.0
    return H


def build_clips_only(seq_length, with_hands=False):
    """
    창 길이를 바꾸거나(Exp 4) 손가락을 추가한(Exp 6) 실험용:
    교차검증 입력(all_clips[_hands]_T{seq_length}.npz)만 만든다.
    기본 데이터셋(X_train.npy 등, 30프레임 포즈)은 건드리지 않는다.
    with_hands=True 이면 프레임마다 [포즈 99 | 손 126] = 225 차원.
    """
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    X_all, y_all, groups_all = [], [], []
    for label, class_dir in enumerate(class_dirs):
        for path in sorted(list(class_dir.glob("*.npz")) + list(class_dir.glob("*.npy"))):
            motion = load_raw_keypoints(path)
            seqs = create_sequences(motion, seq_length, pad_short=True)
            if with_hands:
                H = load_hand_features(path, class_dir.name)
                # 손 특징도 포즈와 같은 방식(같은 패딩·창 위치)으로 자른다
                if 0 < len(H) < seq_length:
                    H = np.concatenate([H, np.repeat(H[-1:], seq_length - len(H), 0)])
                hseqs = [H[st:st + seq_length]
                         for st in range(0, len(H) - seq_length + 1, STRIDE)]
                seqs = [np.concatenate([p_, h_], axis=1) for p_, h_ in zip(seqs, hseqs)]
            X_all.extend(seqs)
            y_all.extend([label] * len(seqs))
            groups_all.extend([source_id(path, class_dir.name)] * len(seqs))
    out = OUTPUT_DIR / (f"all_clips_hands_T{seq_length}.npz" if with_hands
                        else f"all_clips_T{seq_length}.npz")
    np.savez(out, X=np.asarray(X_all, dtype=np.float32),
             y=np.asarray(y_all, dtype=np.int64), groups=np.asarray(groups_all))
    print(f"Saved {out.name}: {len(X_all)} clips, shape {np.asarray(X_all).shape}")


# ---------------------------------------------------------------------------
# Exp 12: 부분 동작(단어) 단위 클립
#   data/unit_boundaries.csv 의 경계(초)로 구간을 두 동작으로 나누고, 짧은 창(기본 15프레임,
#   간격 5)마다 창 가운데 프레임이 속한 동작을 라벨로 붙인다.
#   문장 판정은 p3 에서 동작 확률을 조합해서 한다.
# ---------------------------------------------------------------------------
UNIT_NAMES = ["잘", "있다", "부탁", "만나다", "반갑다"]
SENTENCE_NAMES = ["hello", "nice_to_meet_you", "please_regards"]
BOUNDARY_CSV = ROOT / "data" / "unit_boundaries.csv"
COMPOSED_DIR = ROOT / "data" / "composed_keypoints"


def build_unit_clips(seq_length=15, stride=5, with_words=False):
    import csv
    with open(BOUNDARY_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    X_all, y_all, sent_all, groups_all, seg_all, src_all = [], [], [], [], [], []
    for r in rows:
        cls, vid, src = r["class"], r["video"], r["source"]
        if src == "composed" and not with_words:
            continue
        if src == "sentence":
            path = INPUT_DIR / cls / f"{cls}_{vid}.npz"
            H = load_hand_features(path, cls)
        else:
            path = COMPOSED_DIR / cls / f"{cls}_{vid}.npz"
            H = load_hand_features(path, hand_path=COMPOSED_DIR / cls / f"{cls}_{vid}_hands.npz")
        motion = load_raw_keypoints(path)
        frames = np.unique(np.load(path, allow_pickle=True)["data"][:, 0].astype(int))
        b_frame = round((float(r["boundary"]) - float(r["start"])) * float(r["fps"]))
        b_pos = int(np.searchsorted(frames, b_frame))   # 포즈 미검출 프레임을 빼고 센 위치
        F = np.concatenate([motion.reshape(len(motion), -1), H], axis=1)   # 포즈 99 | 손 126
        if len(F) < seq_length:
            F = np.concatenate([F, np.repeat(F[-1:], seq_length - len(F), 0)])
        u1, u2 = UNIT_NAMES.index(r["unit1"]), UNIT_NAMES.index(r["unit2"])
        for st in range(0, len(F) - seq_length + 1, stride):
            center = st + seq_length // 2
            X_all.append(F[st:st + seq_length])
            y_all.append(u1 if center < b_pos else u2)
            sent_all.append(SENTENCE_NAMES.index(cls))
            groups_all.append(vid.split("+")[0] if src == "composed" else vid)
            seg_all.append(f"{cls}_{vid}")
            src_all.append(src)
    name = f"unit_clips_hands_T{seq_length}{'_words' if with_words else ''}.npz"
    np.savez(OUTPUT_DIR / name, X=np.asarray(X_all, dtype=np.float32),
             y=np.asarray(y_all, dtype=np.int64), sentence=np.asarray(sent_all, dtype=np.int64),
             groups=np.asarray(groups_all), segment=np.asarray(seg_all), source=np.asarray(src_all),
             unit_names=np.asarray(UNIT_NAMES))
    counts = np.bincount(y_all, minlength=len(UNIT_NAMES))
    print(f"Saved {name}: {len(X_all)} clips, {len(set(seg_all))} segments | "
          + ", ".join(f"{u} {c}" for u, c in zip(UNIT_NAMES, counts)))


def build_dataset():
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    # 교차검증용: 모든 클립 + 클립이 나온 원본 영상 ID (p3 --cv / --split-seeds 에서 사용)
    X_all, y_all, groups_all = [], [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                sequences = create_sequences(motion)

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                X_all.extend(sequences)
                y_all.extend([label] * len(sequences))
                groups_all.extend([source_id(path, class_dir.name)] * len(sequences))

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    np.savez(
        OUTPUT_DIR / "all_clips.npz",
        X=np.asarray(X_all, dtype=np.float32),
        y=np.asarray(y_all, dtype=np.int64),
        groups=np.asarray(groups_all),
    )

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)
    print("All clips:", len(X_all), "from", len(set(groups_all)), "source videos")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH,
                        help="창 길이(프레임). 기본값이 아니면 all_clips_T{n}.npz 만 만든다")
    parser.add_argument("--hands", action="store_true",
                        help="손가락 21점 추가 (Exp 6) → all_clips_hands_T{n}.npz")
    parser.add_argument("--units", action="store_true",
                        help="Exp 12: 부분 동작 단위 클립 (data/unit_boundaries.csv 필요)")
    parser.add_argument("--stride", type=int, default=5, help="--units 창 간격")
    parser.add_argument("--words", action="store_true",
                        help="--units 에 단어 영상 이어 붙인 구간(data/composed_keypoints)도 포함")
    args = parser.parse_args()
    if args.units:
        build_unit_clips(15 if args.seq_length == SEQ_LENGTH else args.seq_length,
                         args.stride, args.words)
    elif args.seq_length == SEQ_LENGTH and not args.hands:
        build_dataset()
    else:
        build_clips_only(args.seq_length, with_hands=args.hands)
