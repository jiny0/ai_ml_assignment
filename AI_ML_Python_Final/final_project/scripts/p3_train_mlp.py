
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    model = ActionMLP(num_classes=3).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


# ---------------------------------------------------------------------------
# 평가 방식 (Experiment 1)
#   기본 실행(main)은 p2가 만든 고정 분할(학습/검증) 1개로 학습하고
#   에폭 중 가장 높은 검증 정확도를 보고한다. 검증 영상이 클래스당 1~2개뿐이라
#   어떤 영상이 검증에 뽑히느냐에 따라 숫자가 크게 흔들린다.
#
#   --split-seeds N : 같은 방식(클래스별 영상 20% 검증)을 분할 시드만 바꿔 N번 반복
#                     → 단일 분할 평가가 얼마나 흔들리는지 확인
#   --cv            : 원본 영상 하나씩 빼고 나머지로 학습하는 교차검증
#                     (leave-one-video-out). 모든 영상이 한 번씩 검증에 쓰이고,
#                     에폭 선택에 검증 데이터를 쓰지 않는다 (마지막 에폭 모델로 평가).
#   결과: results/{tag}/  (confusion_matrix.png, cv_result.json 등)
# ---------------------------------------------------------------------------
import json
import argparse
import matplotlib
matplotlib.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

RESULT_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# 입력 정규화 (Experiment 2)
#   BlazePose world 좌표는 골반 중심·미터 단위지만, 사람마다 체형(어깨 높이·너비),
#   자세, 카메라 각도가 달라 같은 동작이라도 좌표값이 크게 다르다.
#   → 매 프레임 두 어깨의 중점을 원점으로 옮기고, 클립 평균 어깨너비로 나눈다.
#     (손이 '몸에 대해 어디에 있는가'만 남기기 위함)
# ---------------------------------------------------------------------------
L_SHOULDER, R_SHOULDER = 11, 12


def normalize_clips(X):
    """X: (N, T, 99) → (N, T, 99), 어깨 중점 원점 + 어깨너비 1"""
    P = X.reshape(len(X), X.shape[1], 33, 3)
    center = (P[:, :, L_SHOULDER] + P[:, :, R_SHOULDER]) / 2          # (N, T, 3)
    width = np.linalg.norm(P[:, :, L_SHOULDER] - P[:, :, R_SHOULDER], axis=-1)
    scale = width.mean(axis=1)[:, None, None, None]                    # 클립 평균
    P = (P - center[:, :, None, :]) / np.maximum(scale, 1e-6)
    return P.reshape(X.shape).astype(np.float32)


# ---------------------------------------------------------------------------
# 사용 관절 선택 (Experiment 3)
#   수어 영상은 대부분 상반신만 나와 골반·다리(23–32)는 MediaPipe가 추측한 값이다.
#   정규화 후 입력 분산의 82%가 이 관절들에서 나오고, 영상마다 일정하게 달라
#   동작이 아니라 '어느 영상인지'를 알려 주는 신호가 된다 → 상반신(0–22)만 사용.
# ---------------------------------------------------------------------------
JOINT_SETS = {
    "all": list(range(33)),
    "upper": list(range(23)),      # 얼굴 0–10 + 어깨·팔·손 11–22
    "none": [],                    # 포즈 안 씀, 손가락만 (Exp 8)
}


HAND_SCALE = 10.0   # 손 좌표(미터, 손 중심 기준, ±0.1 m) → 어깨너비 정규화된 포즈와 비슷한 크기로


def align_dominant(X):
    """
    우세손 정렬 (Experiment 9).
    클립마다 두 손목(BlazePose 15, 16)의 이동 거리를 비교해, 더 많이 움직이는 손을
    우세손으로 보고 그 손이 항상 '오른손' 자리에 오도록 좌우 반전한다.
    → 왼손잡이 수어자·표시 없는 거울 영상 등으로 우세손이 섞인 문제(Exp 7 분석)를 줄임.
    """
    P = X[:, :, :99].reshape(len(X), X.shape[1], 33, 3)
    move = np.linalg.norm(np.diff(P[:, :, [15, 16]], axis=1), axis=-1).sum(axis=1)  # (N, 2)
    flip = move[:, 0] > move[:, 1]
    X = X.copy()
    if flip.any():
        X[flip] = mirror_clips(X[flip])
    return X


def make_feature_fn(norm, joints, dominant=False):
    """
    입력 (N, T, 99) 또는 손가락 포함 (N, T, 225 = 포즈 99 + 손 126).
    포즈 부분만 정규화·관절 선택을 하고, 손 부분은 크기만 맞춰 뒤에 붙인다.
    dominant=True 이면 먼저 우세손 정렬을 한다.
    """
    idx = JOINT_SETS[joints]

    def fn(X):
        if dominant:
            X = align_dominant(X)
        pose, hands = X[:, :, :99], X[:, :, 99:]
        if norm:
            pose = normalize_clips(pose)
        P = pose.reshape(len(X), X.shape[1], 33, 3)[:, :, idx]
        P = P.reshape(len(X), X.shape[1], -1)
        if hands.shape[2]:
            P = np.concatenate([P, hands * HAND_SCALE], axis=2)
        return P.astype(np.float32)
    return fn


FEATURE_FN = None   # --norm / --joints 로 설정


# ---------------------------------------------------------------------------
# 1D-CNN (Experiment 5)
#   MLP는 프레임 위치마다 다른 가중치를 써서, 같은 동작이 창 안에서 조금만
#   늦게 나와도 다른 입력이 되고, 창이 길어지면 파라미터가 비례해 늘어난다(Exp 4).
#   → 시간 축으로 같은 필터를 공유하는 합성곱 + 시간 전역 평균 풀링.
#     창 길이와 무관하게 파라미터 수가 같고, 동작 위치가 바뀌어도 같은 특징을 잡는다.
# ---------------------------------------------------------------------------
class ActionCNN(nn.Module):
    def __init__(self, num_features, num_classes, hidden=64, kernel=5, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                 # x: (N, T, F)
        h = self.conv(x.transpose(1, 2))  # (N, hidden, T)
        return self.head(h.mean(dim=2))   # 시간 전역 평균 풀링


MODEL_TYPE = "mlp"   # --model 로 변경


def build_model(num_classes, input_size=30 * 99, num_features=99):
    if MODEL_TYPE == "cnn":
        return ActionCNN(num_features, num_classes)
    return ActionMLP(input_size=input_size, num_classes=num_classes)


CLIPS_FILE = "all_clips.npz"   # --clips 로 변경 (Exp 4: all_clips_T60.npz)


# ---------------------------------------------------------------------------
# 좌우 반전 증강 (Experiment 7)
#   Exp 6에서 남은 오류가 거울모드 영상에 몰렸다. 거울모드 처리 오류나 왼손잡이
#   수어자처럼 영상마다 주로 쓰는 손이 다르면, 같은 문장도 좌우가 바뀐 입력이 된다.
#   → 학습 클립마다 좌우를 바꾼 복사본을 추가한다 (평가 영상에는 적용하지 않음).
#   포즈: x → -x, 왼/오 관절 번호 교환 / 손: 왼손·오른손 블록 교환, x → -x
# ---------------------------------------------------------------------------
POSE_LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14),
                 (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
                 (27, 28), (29, 30), (31, 32)]
MIRROR_AUG = False   # --mirror-aug


def mirror_clips(X):
    """원본 입력 (N, T, 99) 또는 (N, T, 225)를 좌우 반전한다."""
    X = X.copy()
    N, T = X.shape[:2]
    pose = X[:, :, :99].reshape(N, T, 33, 3)
    pose[..., 0] *= -1
    perm = list(range(33))
    for a, b in POSE_LR_PAIRS:
        perm[a], perm[b] = b, a
    X[:, :, :99] = pose[:, :, perm].reshape(N, T, 99)
    if X.shape[2] > 99:
        hands = X[:, :, 99:].reshape(N, T, 2, 21, 3)[:, :, ::-1].copy()
        hands[..., 0] *= -1
        X[:, :, 99:] = hands.reshape(N, T, 126)
    return X


# ---------------------------------------------------------------------------
# 데이터 증강 (Experiment 10)
#   Exp 9: 학습 정확도 1.00, 교차검증 0.79 → 18명분 데이터를 외우고 있다.
#   사람마다 다른 것(손 크기, 동작 속도, 키포인트 추정 흔들림)을 학습 때 무작위로
#   바꾼 복사본을 만들어, 그런 차이에 덜 민감하게 한다. (학습 데이터에만 적용)
#     - 속도: 0.8~1.2배로 시간축 다시 샘플링 (창 길이는 그대로)
#     - 크기: 0.9~1.1배
#     - 흔들림: 가우시안 잡음 σ = 0.02 (특징 단위, 손 좌표 ×10 기준 약 2 mm)
# ---------------------------------------------------------------------------
AUG_COPIES = 0   # --aug K


def augment(X, copies, seed):
    rng = np.random.default_rng(seed)
    N, T, F = X.shape
    t = np.arange(T)
    out = []
    for _ in range(copies):
        A = np.empty_like(X)
        for i in range(N):
            speed = rng.uniform(0.8, 1.2)
            center = rng.uniform(0, T - 1)
            src = np.clip(center + (t - center) * speed, 0, T - 1)
            lo = np.floor(src).astype(int)
            hi = np.minimum(lo + 1, T - 1)
            w = (src - lo)[:, None]
            A[i] = X[i, lo] * (1 - w) + X[i, hi] * w
        A *= rng.uniform(0.9, 1.1, size=(N, 1, 1))
        A += rng.normal(0, 0.02, size=A.shape)
        out.append(A.astype(np.float32))
    return np.concatenate(out) if out else X[:0]


def load_all_clips(raw=False):
    d = np.load(DATA_DIR / CLIPS_FILE)
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    if raw:
        return d["X"], d["y"], d["groups"], class_names
    X = d["X"] if FEATURE_FN is None else FEATURE_FN(d["X"])
    return X, d["y"], d["groups"], class_names


def featurize(X):
    return X if FEATURE_FN is None else FEATURE_FN(X)


def train_model(X, y, num_classes, seed, epochs=EPOCHS, X_val=None, y_val=None):
    """학습 후 (마지막 에폭 모델, 에폭별 검증 정확도 리스트)를 돌려준다."""
    torch.manual_seed(seed)
    model = build_model(num_classes, input_size=X.shape[1] * X.shape[2],
                        num_features=X.shape[2])
    loader = DataLoader(
        TensorDataset(torch.tensor(X, dtype=torch.float32),
                      torch.tensor(y, dtype=torch.long)),
        batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(seed))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    val_hist = []
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        if X_val is not None:
            val_hist.append(float((predict(model, X_val).argmax(1) == y_val).mean()))
    return model, val_hist


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X, dtype=torch.float32)), 1).numpy()


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def save_confusion_png(cm, class_names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(cm)), class_names, rotation=20)
    ax.set_yticks(range(len(cm)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_split_seeds(n_seeds, tag):
    """p2와 같은 방식(클래스별로 영상 20%를 검증)의 단일 분할을 시드만 바꿔 반복."""
    X, y, groups, class_names = load_all_clips()
    rows = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        val_mask = np.zeros(len(y), bool)
        for c in range(len(class_names)):
            vids = sorted(set(groups[y == c]))
            rng.shuffle(vids)
            n_val = min(max(1, round(len(vids) * 0.2)), len(vids) - 1)
            val_mask |= (y == c) & np.isin(groups, vids[:n_val])
        _, hist = train_model(X[~val_mask], y[~val_mask], len(class_names), seed,
                              X_val=X[val_mask], y_val=y[val_mask])
        rows.append({"seed": seed,
                     "val_videos": sorted(set(groups[val_mask])),
                     "n_val_clips": int(val_mask.sum()),
                     "best_val_acc": max(hist), "last_val_acc": hist[-1]})
        print(f"split seed {seed}: val clips {val_mask.sum():3d} | "
              f"best {max(hist):.3f} | last {hist[-1]:.3f}")
    best = np.array([r["best_val_acc"] for r in rows])
    last = np.array([r["last_val_acc"] for r in rows])
    print(f"\nbest-epoch val acc: mean {best.mean():.3f} ± {best.std():.3f} "
          f"(min {best.min():.3f}, max {best.max():.3f})")
    print(f"last-epoch val acc: mean {last.mean():.3f} ± {last.std():.3f} "
          f"(min {last.min():.3f}, max {last.max():.3f})")
    out = RESULT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "split_seeds.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def run_cv(seeds, tag):
    """원본 영상 단위 leave-one-video-out 교차검증."""
    X_raw, y, groups, class_names = load_all_clips(raw=True)
    X = featurize(X_raw)
    n = len(class_names)
    videos = sorted(set(groups))
    summary = []
    for seed in seeds:
        probs = np.zeros((len(y), n), dtype=np.float32)
        for v in videos:
            test = groups == v
            X_tr, y_tr = X[~test], y[~test]
            if MIRROR_AUG:
                X_tr = np.concatenate([X_tr, featurize(mirror_clips(X_raw[~test]))])
                y_tr = np.concatenate([y_tr, y_tr])
            if AUG_COPIES:
                X_tr = np.concatenate([X_tr, augment(X_tr, AUG_COPIES, seed)])
                y_tr = np.tile(y_tr, AUG_COPIES + 1)
            model, _ = train_model(X_tr, y_tr, n, seed)
            probs[test] = predict(model, X[test])
        pred = probs.argmax(1)
        cm = confusion(y, pred, n)
        recall = cm.diagonal() / cm.sum(1)
        # 영상 단위 판정: 영상(클래스별 구간)마다 클립 확률 평균의 argmax
        vid_true, vid_pred, per_video = [], [], []
        for v in videos:
            for c in sorted(set(y[groups == v])):
                m = (groups == v) & (y == c)
                vp = int(probs[m].mean(0).argmax())
                vid_true.append(c)
                vid_pred.append(vp)
                per_video.append({"video": str(v), "true": class_names[c],
                                  "pred": class_names[vp], "clips": int(m.sum()),
                                  "clip_acc": float((pred[m] == c).mean())})
        res = {"seed": seed,
               "clip_acc": float((pred == y).mean()),
               "macro_recall": float(recall.mean()),
               "per_class_recall": dict(zip(class_names, recall.round(3).tolist())),
               "video_acc": float(np.mean(np.array(vid_true) == np.array(vid_pred))),
               "confusion": cm.tolist(),
               "video_confusion": confusion(vid_true, vid_pred, n).tolist(),
               "per_video": per_video}
        summary.append(res)
        print(f"seed {seed}: sentence(video) acc {res['video_acc']:.3f} | clip acc "
              f"{res['clip_acc']:.3f} | macro recall {res['macro_recall']:.3f} | "
              f"recall {res['per_class_recall']}")

    out = RESULT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    total_cm = np.sum([r["confusion"] for r in summary], axis=0)
    for key in ("video_acc", "clip_acc", "macro_recall"):
        vals = np.array([r[key] for r in summary])
        print(f"{key:13s}: {vals.mean():.3f} ± {vals.std():.3f}")
    print("confusion (rows=true, cols=pred, 시드 합계):", class_names)
    print(total_cm)
    save_confusion_png(
        total_cm, class_names, out / "confusion_matrix.png",
        f"{tag} | leave-one-video-out, {len(seeds)} seeds\n"
        f"clip acc {np.mean([r['clip_acc'] for r in summary]):.3f}")
    save_sentence_confusion(summary, class_names, out, tag, len(seeds))
    with open(out / "cv_result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"saved → {out}")


# ---------------------------------------------------------------------------
# 주 지표: 문장(구간) 단위 판정
#   라벨이 '문장'이고, hello·regards의 첫 1초는 같은 동작('잘')이라 1초 클립 단위
#   라벨은 원리적으로 모호하다(첫 클립 정확도 0.40~0.62, 마지막 클립 0.95~1.00).
#   → 구간의 클립 확률을 평균해 문장 하나로 판정하는 정확도를 주 지표로 쓴다.
#     클립 정확도는 보조 지표로 함께 보고한다.
# ---------------------------------------------------------------------------
def sentence_confusion(summary, n):
    """시드별 per_video 결과를 합친 문장 단위 혼동 행렬"""
    cm = np.zeros((n, n), dtype=int)
    for r in summary:
        names = list(r["per_class_recall"])
        for v in r["per_video"]:
            cm[names.index(v["true"]), names.index(v["pred"])] += 1
    return cm


def save_sentence_confusion(summary, class_names, out, tag, n_seeds):
    cm = sentence_confusion(summary, len(class_names))
    acc = np.mean([r["video_acc"] for r in summary])
    save_confusion_png(cm, class_names, out / "confusion_matrix_sentence.png",
                       f"{tag} | sentence-level, leave-one-video-out\n"
                       f"{n_seeds} seeds x {len(summary[0]['per_video'])} segments | acc {acc:.3f}")
    print("sentence confusion (rows=true, 시드 합계):\n", cm)


EXPERIMENTS = [   # (tag, 보고서용 이름)
    ("baseline_mlp", "Exp1 baseline"),
    ("exp2_norm", "Exp2 norm"),
    ("exp3_upper", "Exp3 upper body"),
    ("exp4_T60", "Exp4 60 frames"),
    ("exp5_cnn_T30", "Exp5 1D-CNN"),
    ("exp6_hands", "Exp6 + fingers"),
    ("exp7_mirror_aug", "Exp7 mirror aug"),
    ("exp8_hands_only", "Exp8 fingers only"),
    ("exp9_dominant", "Exp9 dominant hand"),
    ("exp10_aug", "Exp10 augment"),
    ("exp11a_with_composed", "Exp11a +data (stitched)"),
    ("exp11_more_data", "Exp11 +data"),
    ("exp12_units_T21", "Exp12 units* (T21)"),   # * 클립 정확도 = 동작 5클래스 (문장 3클래스와 직접 비교 불가)
]
FINAL_TAG = "exp11_more_data"


def summarize():
    """모든 실험의 교차검증 결과를 문장 단위 중심으로 표·그래프로 정리"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for tag, label in EXPERIMENTS:
        path = RESULT_DIR / tag / "cv_result.json"
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        names = list(r[0]["per_class_recall"])
        v = np.array([x["video_acc"] for x in r])
        c = np.array([x["clip_acc"] for x in r])
        rows.append({"tag": tag, "label": label, "sentence_acc": v.mean(), "sentence_std": v.std(),
                     "clip_acc": c.mean(), "clip_std": c.std(),
                     "sentence_correct": f"{int(round(v.mean() * len(r[0]['per_video'])))}"
                                         f"/{len(r[0]['per_video'])}"})
        if tag in ("baseline_mlp", FINAL_TAG):
            save_sentence_confusion(r, names, RESULT_DIR / tag, tag, len(r))
    df = pd_table(rows)
    print(df)
    with open(RESULT_DIR / "summary.md", "w", encoding="utf-8") as f:
        f.write("| 실험 | 문장 단위 정확도 (주 지표) | 맞힌 구간 (평균) | 클립 정확도 (보조) |\n|---|---|---|---|\n")
        for r in rows:
            star = "**" if r["tag"] == FINAL_TAG else ""
            f.write(f"| {star}{r['label']}{star} | {star}{r['sentence_acc']:.3f} ± {r['sentence_std']:.3f}{star}"
                    f" | {r['sentence_correct']} | {r['clip_acc']:.3f} ± {r['clip_std']:.3f} |\n")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(rows))
    ax.plot(x, [r["sentence_acc"] for r in rows], "-o", color="#257de0", lw=2, ms=8,
            mec="white", mew=2, label="문장 단위 (주 지표)", zorder=3)
    ax.plot(x, [r["clip_acc"] for r in rows], "-o", color="#f47230", lw=2, ms=8,
            mec="white", mew=2, label="클립 단위 (보조)", zorder=3)
    ax.axhline(1 / 3, color="#666666", lw=1, ls="--")
    ax.text(len(rows) - 0.5, 1 / 3 + 0.015, "찍기 0.33", ha="right", fontsize=8, color="#666666")
    for i, r in enumerate(rows):
        if r["tag"] == FINAL_TAG:
            ax.annotate(f"최종 {r['sentence_acc']:.2f}", (i, r["sentence_acc"]),
                        xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(x, [r["label"] for r in rows], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("교차검증 정확도")
    ax.grid(axis="y", color="#e5e5e5")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("실험별 정확도 (영상 단위 leave-one-video-out, 시드 3개 평균)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "experiment_progress.png", dpi=150)
    print(f"saved → {RESULT_DIR / 'summary.md'}, experiment_progress.png")


def pd_table(rows):
    import pandas as pd
    return pd.DataFrame(rows)[["label", "sentence_acc", "sentence_std", "sentence_correct",
                               "clip_acc", "clip_std"]].round(3)


# ---------------------------------------------------------------------------
# Exp 12: 부분 동작(단어) 단위 학습 + 문장 조합 판정
#   p2 --units 가 만든 unit_clips_*.npz (라벨 = 잘/있다/부탁/만나다/반갑다)로 학습하고,
#   문장은 '첫 동작 → 둘째 동작' 순서 템플릿에 맞춰 판정한다.
#     안녕하세요 = 잘 → 있다, 만나서 반갑습니다 = 만나다 → 반갑다, 잘 부탁드립니다 = 잘 → 부탁
#   판정: 문장 템플릿마다, 창 순서를 한 지점 k에서 둘로 나눠 앞은 첫 동작·뒤는 둘째 동작의
#   로그 확률 합이 최대가 되는 k를 찾고(2-상태 정렬), 그 점수가 가장 높은 문장을 고른다.
# ---------------------------------------------------------------------------
SENTENCE_TEMPLATES = {"hello": ("잘", "있다"), "nice_to_meet_you": ("만나다", "반갑다"),
                      "please_regards": ("잘", "부탁")}


def decode_sentence(probs, unit_names):
    """probs: (창 수, 동작 수), 시간 순서. → (문장, {문장: 점수}, 경계 창 위치)"""
    logp = np.log(probs + 1e-6)
    T = len(logp)
    scores, splits = {}, {}
    for sent, (u1, u2) in SENTENCE_TEMPLATES.items():
        a, b = logp[:, unit_names.index(u1)], logp[:, unit_names.index(u2)]
        if T == 1:
            scores[sent], splits[sent] = (a[0] + b[0]) / 2, 1
            continue
        ca, cb = np.cumsum(a), np.cumsum(b[::-1])[::-1]       # 앞 k개 합, 뒤 합
        cand = [(ca[k - 1] + cb[k]) / T for k in range(1, T)]
        k = int(np.argmax(cand))
        scores[sent], splits[sent] = float(cand[k]), k + 1
    best = max(scores, key=scores.get)
    return best, scores, splits[best]


def run_unit_cv(seeds, tag):
    d = np.load(DATA_DIR / CLIPS_FILE)
    unit_names = d["unit_names"].tolist()
    X, y, sent, groups = featurize(d["X"]), d["y"], d["sentence"], d["groups"]
    seg, src = d["segment"], d["source"]
    sent_names = list(SENTENCE_TEMPLATES)
    n = len(unit_names)
    is_sent = src == "sentence"
    summary = []
    for seed in seeds:
        probs = np.zeros((len(y), n), dtype=np.float32)
        for v in sorted(set(groups)):
            test = groups == v
            model, _ = train_model(X[~test], y[~test], n, seed)
            probs[test] = predict(model, X[test])
        pred = probs.argmax(1)
        cm = confusion(y[is_sent], pred[is_sent], n)
        recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
        per_video, s_true, s_pred = [], [], []
        for sg in dict.fromkeys(seg[is_sent]):
            m = seg == sg
            ps, scores, k = decode_sentence(probs[m], unit_names)
            t = sent_names[int(sent[m][0])]
            # 동작 예측 순서 (연속 중복 제거)
            seq = [unit_names[i] for i in pred[m]]
            runs = [u for i, u in enumerate(seq) if i == 0 or u != seq[i - 1]]
            true_k = int(np.argmax(y[m] != y[m][0])) if (y[m] != y[m][0]).any() else int(m.sum())
            per_video.append({"video": str(groups[m][0]), "true": t, "pred": ps, "clips": int(m.sum()),
                              "clip_acc": float((pred[m] == y[m]).mean()),
                              "unit_sequence": " → ".join(runs),
                              "boundary_true": true_k, "boundary_pred": k,
                              "scores": {s_: round(v_, 3) for s_, v_ in scores.items()}})
            s_true.append(sent_names.index(t)); s_pred.append(sent_names.index(ps))
        res = {"seed": seed,
               "video_acc": float(np.mean(np.array(s_true) == np.array(s_pred))),
               "clip_acc": float((pred[is_sent] == y[is_sent]).mean()),
               "macro_recall": float(recall.mean()),
               "per_class_recall": dict(zip(unit_names, recall.round(3).tolist())),
               "word_clip_acc": float((pred[~is_sent] == y[~is_sent]).mean()) if (~is_sent).any() else None,
               "confusion": cm.tolist(),
               "video_confusion": confusion(s_true, s_pred, 3).tolist(),
               "per_video": per_video}
        summary.append(res)
        print(f"seed {seed}: sentence acc {res['video_acc']:.3f} | unit clip acc "
              f"{res['clip_acc']:.3f} | macro {res['macro_recall']:.3f} | {res['per_class_recall']}")
    out = RESULT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    for key in ("video_acc", "clip_acc", "macro_recall"):
        vals = np.array([r[key] for r in summary])
        print(f"{key:13s}: {vals.mean():.3f} ± {vals.std():.3f}")
    ucm = np.sum([r["confusion"] for r in summary], axis=0)
    scm = np.sum([r["video_confusion"] for r in summary], axis=0)
    print("unit confusion (rows=true):", unit_names); print(ucm)
    print("sentence confusion:"); print(scm)
    save_confusion_png(ucm, unit_names, out / "confusion_matrix_units.png",
                       f"{tag} | unit clips, leave-one-video-out, {len(seeds)} seeds\n"
                       f"unit acc {np.mean([r['clip_acc'] for r in summary]):.3f}")
    save_confusion_png(scm, sent_names, out / "confusion_matrix_sentence.png",
                       f"{tag} | sentence (unit template decoding)\n"
                       f"acc {np.mean([r['video_acc'] for r in summary]):.3f}")
    for r in summary[:1]:
        for v in r["per_video"]:
            if v["true"] != v["pred"] or v["clip_acc"] < 0.7:
                print(f"  {v['true']:17s} {v['video']:12s} → {v['pred']:17s} unit acc {v['clip_acc']:.2f} | "
                      f"{v['unit_sequence']} | 경계 정답 {v['boundary_true']} 예측 {v['boundary_pred']}")
    with open(out / "cv_result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"saved → {out}")


FINAL_MODEL_PATH = MODEL_DIR / "final_model.pth"
FINAL_CONFIG_PATH = MODEL_DIR / "final_config.json"


def train_final(args):
    """
    최종 모델: 교차검증으로 고른 설정으로 전체 학습 영상(20구간)을 모두 써서 학습·저장.
    p4_predict.py 가 final_config.json 을 읽어 같은 전처리를 적용한다.
    """
    X, y, groups, class_names = load_all_clips()
    X_tr, y_tr = X, y
    if AUG_COPIES:
        X_tr = np.concatenate([X, augment(X, AUG_COPIES, 0)])
        y_tr = np.tile(y, AUG_COPIES + 1)
    model, _ = train_model(X_tr, y_tr, len(class_names), seed=0)
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    config = {
        "clips": CLIPS_FILE, "norm": args.norm, "joints": args.joints,
        "dominant": args.dominant, "model": MODEL_TYPE, "aug_copies": AUG_COPIES,
        "seq_length": int(X.shape[1]), "num_features": int(X.shape[2]),
        "class_names": class_names, "epochs": EPOCHS, "lr": LEARNING_RATE,
        "batch_size": BATCH_SIZE, "train_clips": int(len(y)),
        "train_videos": int(len(set(groups))),
        "train_acc": float((predict(model, X).argmax(1) == y).mean()),
    }
    with open(FINAL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"saved → {FINAL_MODEL_PATH}")
    print(json.dumps(config, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true",
                        help="원본 영상 단위 leave-one-video-out 교차검증")
    parser.add_argument("--split-seeds", type=int, default=0,
                        help="단일 분할 평가를 분할 시드만 바꿔 N번 반복")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                        help="--cv 에서 쓸 학습 시드")
    parser.add_argument("--tag", default="baseline_mlp", help="results/ 하위 폴더 이름")
    parser.add_argument("--norm", action="store_true",
                        help="어깨 중점 원점 + 어깨너비 정규화 (Exp 2)")
    parser.add_argument("--joints", choices=list(JOINT_SETS), default="all",
                        help="사용할 관절 (Exp 3: upper = 상반신 0–22)")
    parser.add_argument("--clips", default="all_clips.npz",
                        help="data/dataset 안의 클립 파일 (Exp 4: all_clips_T60.npz)")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="mlp",
                        help="mlp = 제공 베이스라인, cnn = 1D-CNN (Exp 5)")
    parser.add_argument("--mirror-aug", action="store_true",
                        help="학습 클립에 좌우 반전 복사본 추가 (Exp 7)")
    parser.add_argument("--units", action="store_true",
                        help="Exp 12: 부분 동작 단위 학습·문장 조합 판정 (--clips unit_clips_*.npz)")
    parser.add_argument("--summary", action="store_true",
                        help="모든 실험 결과를 문장 단위 중심 표·그래프로 정리")
    parser.add_argument("--final", action="store_true",
                        help="고른 설정으로 전체 데이터 학습 → checkpoints/final_model.pth")
    parser.add_argument("--dominant", action="store_true",
                        help="더 많이 움직이는 손을 오른손 자리로 맞춤 (Exp 9)")
    parser.add_argument("--aug", type=int, default=0,
                        help="학습 클립마다 속도·크기·잡음 증강 복사본 K개 추가 (Exp 10)")
    args = parser.parse_args()
    AUG_COPIES = args.aug
    MIRROR_AUG = args.mirror_aug
    CLIPS_FILE = args.clips
    MODEL_TYPE = args.model
    if args.norm or args.joints != "all" or args.dominant:
        FEATURE_FN = make_feature_fn(args.norm, args.joints, args.dominant)

    if args.summary:
        summarize()
    elif args.final:
        train_final(args)
    elif args.split_seeds:
        run_split_seeds(args.split_seeds, args.tag)
    elif args.cv and args.units:
        run_unit_cv(args.seeds, args.tag)
    elif args.cv:
        run_cv(args.seeds, args.tag)
    else:
        main()
