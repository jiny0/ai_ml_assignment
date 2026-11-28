import os
import argparse
import numpy as np
import pandas as pd
from glob import glob
import os, sys
from scipy.signal import butter, filtfilt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
PLOT_DIR = os.path.join(ROOT, "data", "output")   # [BONUS] 그래프/지표 저장 위치

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


# =============================================================================
# [BONUS] 추가 후처리
#   제공된 후처리(create_height_corrected_target)의 한계를 보완한다.
#     - 기준이 발끝(31,32)뿐 → 뒤꿈치/발목이 바닥 아래로 내려가 clamp 로 눌림
#     - 프레임별 바닥 재설정 + 지터 미처리 → 오히려 지터 증가
#     - 뼈 길이 변동, 발 미끄러짐 미처리
#   Pipeline (raw → bonus)
#     1) 이상치 제거   : 관절 속도 스파이크(median + k*MAD) 프레임을 선형 보간
#     2) 시간축 스무딩 : Butterworth low-pass (zero-phase filtfilt, 6Hz)
#     3) 뼈 길이 고정 : 시퀀스 median 길이(좌우 평균)로 골반→말단 순서 재투영
#     4) 바닥 보정    : 발목·뒤꿈치·발끝(27~32) 전체 최저점 = 0 → clamp 불필요
#     5) 발 고정      : 접지된 발이 미끄러지지 않도록 수평 root 이동(x,z) 추정
#   순서 비교 실험 결과 스무딩→뼈→바닥 순서가 침투 0 + 뼈 std 최소라 채택.
# =============================================================================

RAW_VIDEOS_DIR = os.path.join(ROOT, "data", "raw_videos")
DEFAULT_FPS = 30.0

FOOT_JOINTS = [27, 28, 29, 30, 31, 32]  # ankle, heel, toe (L/R)

# 골반에서 바깥쪽으로 가는 kinematic tree (parent, child)
TREE = [
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),   # left leg / foot
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),   # right leg / foot
    (23, 11), (11, 13), (13, 15),                        # left torso / arm
    (24, 12), (12, 14), (14, 16),                        # right torso / arm
]
# 길이를 강제하지 않는 관절은 부모를 따라 강체 이동
FOLLOW = {
    **{j: "head" for j in range(11)},       # 얼굴 0~10 → 어깨 중심
    17: 15, 19: 15, 21: 15,                 # 왼손 손가락 → 왼손목
    18: 16, 20: 16, 22: 16,                 # 오른손 손가락 → 오른손목
}
# 평가용 뼈 (viser 시각화와 동일)
EVAL_BONES = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]
LR_PAIRS = {  # 좌우 대칭 뼈 → 같은 길이 사용
    (23, 25): (24, 26), (25, 27): (26, 28), (27, 29): (28, 30),
    (29, 31): (30, 32), (27, 31): (28, 32), (23, 11): (24, 12),
    (11, 13): (12, 14), (13, 15): (14, 16),
}


def get_video_fps(base):
    """data/raw_videos/{base}.mp4 에서 fps 를 읽는다. 없으면 30fps."""
    for path in glob(os.path.join(RAW_VIDEOS_DIR, "*.mp4")):
        if os.path.basename(path).startswith(base[:20]):
            try:
                import cv2
                fps = cv2.VideoCapture(path).get(cv2.CAP_PROP_FPS)
                if fps and fps > 0:
                    return float(fps)
            except Exception:
                pass
    return DEFAULT_FPS


# --- 1) Outlier removal ------------------------------------------------------
def remove_outliers(seq, k=6.0):
    """관절별 속도 스파이크를 찾아 해당 프레임 위치를 선형 보간."""
    seq = seq.copy()
    T, J, _ = seq.shape
    vel = np.linalg.norm(np.diff(seq, axis=0), axis=-1)          # (T-1, J)
    med = np.median(vel, axis=0)
    mad = np.median(np.abs(vel - med), axis=0) + 1e-6
    spike = vel > med + k * 1.4826 * mad                          # (T-1, J)

    # 스파이크가 들어오고(t-1→t) 나가는(t→t+1) 프레임 t 를 이상치로 표시
    bad = np.zeros((T, J), dtype=bool)
    bad[1:-1] = spike[:-1] & spike[1:]
    n_bad = int(bad.sum())

    t = np.arange(T)
    for j in range(J):
        if bad[:, j].any():
            good = ~bad[:, j]
            for d in range(3):
                seq[bad[:, j], j, d] = np.interp(t[bad[:, j]], t[good], seq[good, j, d])
    return seq, n_bad


# --- 2) Temporal smoothing ---------------------------------------------------
def lowpass(seq, fps, cutoff=6.0, order=4):
    """Zero-phase Butterworth low-pass. 사람 동작은 대부분 6Hz 이하."""
    b, a = butter(order, cutoff / (fps / 2.0), btype="low")
    padlen = min(3 * max(len(a), len(b)), seq.shape[0] - 1)
    return filtfilt(b, a, seq, axis=0, padlen=padlen)


# --- 3) Bone length constraint -----------------------------------------------
def target_bone_lengths(seq):
    L = {}
    for p, c in TREE:
        L[(p, c)] = np.median(np.linalg.norm(seq[:, c] - seq[:, p], axis=-1))
    for a, b in LR_PAIRS.items():                 # 좌우 대칭화
        m = 0.5 * (L[a] + L[b])
        L[a] = L[b] = m
    L[(23, 24)] = np.median(np.linalg.norm(seq[:, 24] - seq[:, 23], axis=-1))
    return L


def enforce_bone_lengths(seq):
    src = seq
    out = seq.copy()
    L = target_bone_lengths(seq)

    # 골반: 중심을 유지한 채 폭만 고정
    hip_c = 0.5 * (src[:, 23] + src[:, 24])
    d = src[:, 24] - src[:, 23]
    d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9
    out[:, 23] = hip_c - 0.5 * L[(23, 24)] * d
    out[:, 24] = hip_c + 0.5 * L[(23, 24)] * d

    # 부모 → 자식 순서로 방향은 유지, 길이만 교체
    # (27,31)/(28,32)는 (29,31)과 중복이라 발끝은 뒤꿈치 기준만 사용
    for p, c in TREE:
        if (p, c) in [(27, 31), (28, 32)]:
            continue
        v = src[:, c] - src[:, p]
        v /= np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9
        out[:, c] = out[:, p] + L[(p, c)] * v

    # 나머지 관절은 부모와 같은 만큼 이동
    sh_shift = 0.5 * ((out[:, 11] - src[:, 11]) + (out[:, 12] - src[:, 12]))
    for j, parent in FOLLOW.items():
        shift = sh_shift if parent == "head" else out[:, parent] - src[:, parent]
        out[:, j] = src[:, j] + shift
    return out


# --- 4) Ground alignment (all foot joints, no clamp) -------------------------
def align_ground(seq):
    seq = seq.copy()
    ground = seq[:, FOOT_JOINTS, 1].min(axis=1)       # (T,)
    seq[:, :, 1] -= ground[:, None]
    return seq


# --- 5) Foot lock: estimate horizontal root motion from contact feet ---------
def detect_contacts(seq, h_thr=0.03, v_thr=0.01):
    """발(뒤꿈치·발끝)이 바닥 근처 & 거의 정지 → 접지."""
    feet = {"L": [29, 31], "R": [30, 32]}
    T = seq.shape[0]
    contact = {}
    for side, js in feet.items():
        h = seq[:, js, 1].min(axis=1)
        p = seq[:, js].mean(axis=1)
        v = np.zeros(T)
        v[1:] = np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=-1)
        contact[side] = (h < h_thr) & (v < v_thr)
    return contact, feet


def foot_lock(seq):
    """접지된 발의 수평 미끄러짐만큼 몸 전체를 반대로 이동 (root x,z 추정)."""
    seq = seq.copy()
    contact, feet = detect_contacts(seq)
    T = seq.shape[0]
    root = np.zeros((T, 2))
    for t in range(1, T):
        deltas = []
        for side, js in feet.items():
            if contact[side][t] and contact[side][t - 1]:
                p1 = seq[t, js][:, [0, 2]].mean(axis=0)
                p0 = seq[t - 1, js][:, [0, 2]].mean(axis=0)
                deltas.append(p1 - p0)
        root[t] = root[t - 1] - (np.mean(deltas, axis=0) if deltas else 0.0)
    seq[:, :, 0] += root[:, 0:1]
    seq[:, :, 2] += root[:, 1:2]
    return seq, contact


def create_bonus_target(raw_seq, fps, use_foot_lock=True, cutoff=6.0):
    """[BONUS] raw (T,33,3) → bonus (T,33,3). 단계별 중간 결과도 함께 반환."""
    stages = {}
    s, n_bad = remove_outliers(raw_seq)
    stages["1_outlier"] = s
    s = lowpass(s, fps, cutoff=cutoff)
    stages["2_smooth"] = s
    s = enforce_bone_lengths(s)
    stages["3_bone"] = s
    s = align_ground(s)
    stages["4_ground"] = s
    if use_foot_lock:
        s, _ = foot_lock(s)
        stages["5_footlock"] = s
    return s, stages, n_bad


# --- Metrics -----------------------------------------------------------------
def compute_metrics(seq, ref_contact=None):
    acc = np.linalg.norm(np.diff(seq, n=2, axis=0), axis=-1)       # (T-2, J)
    vel = np.linalg.norm(np.diff(seq, axis=0), axis=-1)
    bone_std = [np.linalg.norm(seq[:, c] - seq[:, p], axis=-1).std() for p, c in EVAL_BONES]
    foot_y = seq[:, FOOT_JOINTS, 1]
    grounded = foot_y.min() > -0.1        # 바닥 보정이 된 시퀀스만 바닥 지표 계산
    T = seq.shape[0]
    m = {
        "jitter_acc_cm": acc[:, 11:].mean() * 100,             # 몸통·팔다리 (얼굴 제외)
        "mean_vel_cm": vel[:, 11:].mean() * 100,
        "bone_len_std_cm": float(np.mean(bone_std)) * 100,
        # 발 관절 중 바닥 아래로 내려간 양 (평균, cm)
        "foot_penetration_cm": np.clip(-foot_y, 0, None).mean() * 100 if grounded else np.nan,
        # clamp 로 y=0 에 눌린 발 관절 수 (프레임마다 바닥 기준 관절 1개는 제외)
        "flattened_foot_joints": int((np.abs(foot_y) < 1e-9).sum()) - T if grounded else np.nan,
        "pelvis_y_range_cm": np.ptp(0.5 * (seq[:, 23, 1] + seq[:, 24, 1])) * 100,
    }
    if ref_contact is not None:  # 접지 구간 발 미끄러짐 (수평 속도)
        sk = []
        for side, js in {"L": [29, 31], "R": [30, 32]}.items():
            p = seq[:, js].mean(axis=1)[:, [0, 2]]
            v = np.linalg.norm(np.diff(p, axis=0), axis=-1)
            c = ref_contact[side][1:] & ref_contact[side][:-1]
            if c.any():
                sk.append(v[c])
        m["foot_skate_cm"] = np.concatenate(sk).mean() * 100 if sk else np.nan
    return m


# --- Plots -------------------------------------------------------------------
PLOT_COLORS = {"raw": "#9aa0a6", "target": "#e8710a", "bonus": "#1a73e8"}


def plot_motion_compare(base, raw, tgt, bon, stages, fps):
    """영상별 4칸 비교 그래프 → data/output/{base}_bonus_compare.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = PLOT_COLORS
    t = np.arange(raw.shape[0]) / fps
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    fig.suptitle(f"{base}: raw vs provided (target) vs bonus", fontsize=12)

    # (a) 발 모양: 뒤꿈치 y - 발끝 y. clamp 는 음수(뒤꿈치가 더 낮음)를 잘라 발을 찌그러뜨림
    side = {"L": (29, 31), "R": (30, 32)}
    flat = {s: int((np.abs(tgt[:, h, 1]) < 1e-9).sum()) for s, (h, _) in side.items()}
    s = max(flat, key=flat.get)
    h, toe = side[s]
    a = ax[0, 0]
    for name, q, lw in [("raw", raw, 1), ("target", tgt, 1.5), ("bonus", bon, 1.5)]:
        a.plot(t, (q[:, h, 1] - q[:, toe, 1]) * 100, color=C[name], lw=lw, label=name)
    a.axhline(0, color="k", lw=0.8)
    a.set_title(f"(a) Foot shape {s}: heel({h}) y - toe({toe}) y\n"
                f"target clamp flattens heel in {flat[s]} frames", fontsize=10)
    a.set_ylabel("Δy (cm)")
    a.legend(fontsize=8)

    # (b) 손목 y (골반 기준) : 스무딩 단계만의 효과
    sm = stages["2_smooth"]
    a = ax[0, 1]
    a.plot(t, raw[:, 15, 1] * 100, color=C["raw"], lw=1, label="raw L-wrist(15)")
    a.plot(t, sm[:, 15, 1] * 100, color=C["bonus"], lw=1.5, label="after outlier+low-pass")
    a.set_title("(b) Wrist height (pelvis origin): jitter smoothed")
    a.set_ylabel("y (cm)")
    a.legend(fontsize=8)

    # (c) 뼈 길이 : 정강이(25-27), 아래팔(13-15)
    a = ax[1, 0]
    for (p, c), ls in [((25, 27), "-"), ((13, 15), "--")]:
        a.plot(t, np.linalg.norm(tgt[:, c] - tgt[:, p], axis=-1) * 100,
               color=C["target"], ls=ls, lw=1, label=f"target {p}-{c}")
        a.plot(t, np.linalg.norm(bon[:, c] - bon[:, p], axis=-1) * 100,
               color=C["bonus"], ls=ls, lw=1.5, label=f"bonus {p}-{c}")
    a.set_title("(c) Bone length: fixed to median")
    a.set_xlabel("time (s)")
    a.set_ylabel("length (cm)")
    a.legend(fontsize=8, ncol=2)

    # (d) 관절 가속도 크기 (지터 지표)
    a = ax[1, 1]
    for name, q in [("raw", raw), ("target", tgt), ("bonus", bon)]:
        acc = np.linalg.norm(np.diff(q, n=2, axis=0), axis=-1)[:, 11:].mean(axis=1) * 100
        a.plot(t[1:-1], acc, color=C[name], lw=1, label=f"{name} (mean {acc.mean():.2f})")
    a.set_title("(d) Mean joint acceleration (jitter)")
    a.set_xlabel("time (s)")
    a.set_ylabel("cm / frame²")
    a.legend(fontsize=8)

    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, f"{base}_bonus_compare.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot → {path}")


def plot_metrics_summary(df):
    """전체 영상 지표 막대그래프 → data/output/bonus_metrics_summary.png"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keep = {"raw": "raw", "target(provided)": "target",
            "bonus:4_ground": "bonus", "bonus:5_footlock": "bonus+footlock"}
    df = df[df.method.isin(keep)].copy()
    df["method"] = df.method.map(keep)
    cols = [("jitter_acc_cm", "Jitter (cm/frame²)"),
            ("bone_len_std_cm", "Bone length std (cm)"),
            ("flattened_foot_joints", "Clamp-flattened foot joints"),
            ("foot_skate_cm", "Foot skating (cm/frame)")]
    colors = {**PLOT_COLORS, "bonus+footlock": "#0b8043"}
    methods = [m for m in keep.values() if m in set(df.method)]
    motions = df.motion.unique()
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    w = 0.8 / len(methods)
    for i, (col, title) in enumerate(cols):
        a = ax[i]
        for k, m in enumerate(methods):
            vals = [df[(df.motion == mo) & (df.method == m)][col].values[0] for mo in motions]
            a.bar(np.arange(len(motions)) + (k - (len(methods) - 1) / 2) * w,
                  np.nan_to_num(vals), w, color=colors[m], label=m)
        a.set_xticks(np.arange(len(motions)))
        a.set_xticklabels([mo.split("_")[0][:9] for mo in motions])
        a.set_title(title, fontsize=10)
        a.grid(axis="y", alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, "bonus_metrics_summary.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved plot → {path}")


def main():
    # [BONUS] 실행 옵션 (옵션 없이 실행하면 기존 동작 + 보너스 후처리)
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-bonus", action="store_true", help="제공된 후처리만 실행")
    ap.add_argument("--no-foot-lock", action="store_true", help="보너스 5단계(발 고정) 끄기")
    ap.add_argument("--cutoff", type=float, default=6.0, help="low-pass cutoff (Hz)")
    ap.add_argument("--no-vis", action="store_true", help="마지막 viser 재생 생략")
    args = ap.parse_args()

    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")
    metric_rows = []

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        if args.no_bonus:
            continue

        # ---------------------------------------
        # 3) [BONUS] Additional post-processing
        # ---------------------------------------
        fps = get_video_fps(base)
        bonus_seq, stages, n_bad = create_bonus_target(
            raw_seq, fps, use_foot_lock=not args.no_foot_lock, cutoff=args.cutoff)
        bonus_out_path = os.path.join(OUT_DIR, f"{base}_bonus.npy")
        np.save(bonus_out_path, bonus_seq)
        print(f"Saved bonus → {bonus_out_path}  (fps={fps:.3f}, outlier joints fixed={n_bad})")
        export_unity_csv(bonus_seq, os.path.join(OUT_DIR, f"{base}_bonus.csv"))

        # ---------------------------------------
        # 4) [BONUS] Metrics + comparison plot
        # ---------------------------------------
        # 접지 판정은 발 고정 전 결과로 통일 (모든 방법에 같은 기준)
        ref_contact, _ = detect_contacts(stages["4_ground"])
        compare = [("raw", raw_seq), ("target(provided)", target_seq)] + \
                  [(f"bonus:{k}", v) for k, v in stages.items()]
        for name, s in compare:
            metric_rows.append({"motion": base, "method": name,
                                **compute_metrics(s, ref_contact)})

        os.makedirs(PLOT_DIR, exist_ok=True)
        plot_motion_compare(base, raw_seq, target_seq, bonus_seq, stages, fps)

    print("\nDone processing all keypoint files.")

    if metric_rows:
        df = pd.DataFrame(metric_rows)
        metrics_path = os.path.join(PLOT_DIR, "bonus_metrics.csv")
        df.to_csv(metrics_path, index=False, float_format="%.3f")
        print(f"Saved metrics → {metrics_path}")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(df.round(3).to_string(index=False))
        plot_metrics_summary(df)

    if args.no_vis:
        return

    # IF you want to visualize the output
    vis = PoseViser(fps=60)
    # raw = np.load(f"./data/processed/Yeonjun_sticky_challenge____yeonjun__txt__shorts_target.npy")
    # print(raw.shape)
    # vis.play_sequence(raw * [1, 1, -1])
    name = "./data/processed/Yeonjun_sticky_challenge____yeonjun__txt__shorts"
    vis.play_two_sequences(np.load(name + "_target.npy") * [1, 1, -1], np.load(name + "_bonus.npy") * [1, 1, -1])

if __name__ == "__main__":
    main()
