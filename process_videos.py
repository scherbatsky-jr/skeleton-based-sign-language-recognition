import os
import json
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
import argparse
from typing import List, Tuple

"""
Preprocess videos with MediaPipe Holistic for skeleton-based SLR (LSA64 / WLASL).

Key improvements vs. typical pipelines:
  • Deterministic bone ordering (sorted MediaPipe connections) for reproducibility.
  • Normalize joints FIRST (center on neck/right-shoulder, scale by shoulder span), then compute bones.
  • Consistent 75-joint layout: 33 pose + 21 left hand + 21 right hand.
  • Optional temporal sub-sampling and max-length truncation.
  • Graceful handling of missing landmarks; outputs are always float32.

Outputs per video_id:
  keypoints: (T, 75, 3)  -> x, y, vis (hands get vis=0 by default)
  bones:     (T, B, 3)   -> bone vectors in same (x,y,*) channel layout (third channel = 0)

The script supports two directory organizations:
  1) WLASL-style (annotation JSON provides gloss and video_id; videos under video_dir/<gloss>/<video_id>.mp4)
  2) LSA64-style (list of class folders under video_dir/<class>/<video>.mp4). For LSA64, provide --dataset lsa64.

IMPORTANT: If the normalization / bone ordering changes compared to previous preprocessing,
           previously trained weights will no longer be numerically aligned. Regenerate features
           and retrain (or at least re-finetune from scratch) for consistency.
"""

# ------------------------- Deterministic MediaPipe edges -------------------------
mp_holistic = mp.solutions.holistic

POSE_EDGES = sorted(list(mp_holistic.POSE_CONNECTIONS))
HAND_EDGES = sorted(list(mp_holistic.HAND_CONNECTIONS))

OFF_LH = 33
OFF_RH = 54

EDGES_75 = POSE_EDGES + [(OFF_LH + a, OFF_LH + b) for (a, b) in HAND_EDGES] + \
           [(OFF_RH + a, OFF_RH + b) for (a, b) in HAND_EDGES]
NUM_BONES = len(EDGES_75)

# ------------------------- Core functions -------------------------

def extract_keypoints(video_path: str, holistic: mp_holistic.Holistic,
                      stride: int = 1) -> np.ndarray:
    """Return (T, 75, 3): 33 pose + 21 LH + 21 RH, channels: x, y, vis.
       Stride > 1 will sub-sample frames for speed.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    frames = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if stride > 1 and (idx % stride != 0):
                idx += 1
                continue
            idx += 1
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            res = holistic.process(image)

            # Pose (33)
            if res.pose_landmarks:
                pose = np.array([[lm.x, lm.y, lm.visibility] for lm in res.pose_landmarks.landmark], dtype=np.float32)
            else:
                pose = np.zeros((33, 3), dtype=np.float32)
            # Left hand (21) — vis=1.0 when detected, 0.0 when missing
            if res.left_hand_landmarks:
                lh = np.array([[lm.x, lm.y, 1.0] for lm in res.left_hand_landmarks.landmark], dtype=np.float32)
            else:
                lh = np.zeros((21, 3), dtype=np.float32)
            # Right hand (21) — vis=1.0 when detected, 0.0 when missing
            if res.right_hand_landmarks:
                rh = np.array([[lm.x, lm.y, 1.0] for lm in res.right_hand_landmarks.landmark], dtype=np.float32)
            else:
                rh = np.zeros((21, 3), dtype=np.float32)

            frames.append(np.concatenate([pose, lh, rh], axis=0))
    finally:
        cap.release()

    if len(frames) == 0:
        return None
    return np.stack(frames, axis=0)


def normalize_joints(joints_75: np.ndarray) -> np.ndarray:
    """Normalize per-frame: translate so neck/right-shoulder (index 12) at origin; scale by shoulder span ||(11)-(12)||.
       joints_75: (T, 75, 3) -> returns same shape float32.
    """
    sk = joints_75.copy()
    origin = sk[:, 12:13, :2]                                  # (T,1,2)
    sk[:, :, :2] = sk[:, :, :2] - origin
    l_sh = sk[:, 11, :2]; r_sh = sk[:, 12, :2]
    shoulder = np.linalg.norm(l_sh - r_sh, axis=1, keepdims=True)  # (T,1)
    shoulder[shoulder < 1e-6] = 1e-6
    scale = shoulder[:, None, :]                                  # (T,1,1)
    sk[:, :, :2] = sk[:, :, :2] / scale
    return sk.astype(np.float32)


def bones_from_joints(joints_75: np.ndarray) -> np.ndarray:
    """Compute bone vectors with deterministic ordering (vectorized).
       Returns (T, NUM_BONES, 3); last channel is set to 0.
    """
    src = np.array([a for a, _ in EDGES_75])
    dst = np.array([c for _, c in EDGES_75])
    out = np.zeros((joints_75.shape[0], NUM_BONES, 3), dtype=np.float32)
    out[:, :, :2] = joints_75[:, src, :2] - joints_75[:, dst, :2]
    return out


def pad_truncate(arr: np.ndarray, max_len: int) -> np.ndarray:
    T = arr.shape[0]
    if T == max_len:
        return arr
    if T > max_len:
        return arr[:max_len]
    pad_shape = (max_len - T,) + arr.shape[1:]
    pad = np.zeros(pad_shape, dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=0)

# ------------------------- Dataset iterators -------------------------

def iter_wlasl_videos(annotation_file: str) -> List[Tuple[str, str]]:
    """Yield (gloss, video_id) from WLASL JSON."""
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    for entry in data:
        gloss = entry['gloss']
        for inst in entry['instances']:
            yield gloss, inst['video_id']


def iter_lsa64_videos(video_dir: str) -> List[str]:
    for fn in sorted(os.listdir(video_dir)):
        if fn.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            yield os.path.splitext(fn)[0]

# ------------------------- Main runner -------------------------

def process_dataset(dataset: str,
                    video_dir: str,
                    annotation_file: str,
                    keypoint_out: str,
                    bone_out: str,
                    max_len: int = 128,
                    stride: int = 1,
                    overwrite: bool = False):
    os.makedirs(keypoint_out, exist_ok=True)
    os.makedirs(bone_out, exist_ok=True)

    if dataset.lower() == 'wlasl':
        iterator = list(iter_wlasl_videos(annotation_file))
        # path_tmpl = lambda gloss, vid: os.path.join(video_dir, gloss, f"{vid}.mp4")
        path_tmpl = lambda _, vid: os.path.join(video_dir, f"{vid}.mp4")
    elif dataset.lower() == 'lsa64':
        iterator = list(iter_lsa64_videos(video_dir))
        path_tmpl = lambda _, vid: os.path.join(video_dir, f"{vid}.mp4")
    else:
        raise ValueError("dataset must be one of: 'wlasl', 'lsa64'")

    print(f"POSE edges: {len(POSE_EDGES)}, HAND edges: {len(HAND_EDGES)} each, TOTAL bones: {NUM_BONES}")
    print(f"Videos to process: {len(iterator)}")

    skipped_missing = []
    skipped_failed = []

    with mp_holistic.Holistic(static_image_mode=False, model_complexity=2,
                               min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        for item in tqdm(iterator, desc=f"Preprocessing {dataset.upper()}"):
            if dataset.lower() == 'wlasl':
                gloss, vid = item
            else:
                gloss, vid = None, item
            video_path = path_tmpl(gloss, vid)
            if not os.path.exists(video_path):
                skipped_missing.append(video_path)
                continue
            kp_path = os.path.join(keypoint_out, f"{vid}.npy")
            bn_path = os.path.join(bone_out,     f"{vid}.npy")

            if (not overwrite) and os.path.exists(kp_path) and os.path.exists(bn_path):
                continue

            joints = extract_keypoints(video_path, holistic, stride=stride)
            if joints is None or joints.size == 0:
                skipped_failed.append(video_path)
                continue

            joints = normalize_joints(joints)                     # normalize FIRST
            bones  = bones_from_joints(joints)                    # then compute bones

            if max_len is not None and max_len > 0:
                joints = pad_truncate(joints, max_len)
                bones  = pad_truncate(bones,  max_len)

            np.save(kp_path, joints)
            np.save(bn_path, bones)

    if skipped_missing:
        print(f"WARNING: {len(skipped_missing)} videos not found on disk.")
    if skipped_failed:
        print(f"WARNING: {len(skipped_failed)} videos failed extraction (no frames / unreadable).")
    if skipped_missing or skipped_failed:
        skipped_log = {"missing": skipped_missing, "failed": skipped_failed}
        log_path = os.path.join(keypoint_out, "skipped_videos.json")
        with open(log_path, 'w') as f:
            json.dump(skipped_log, f, indent=2)
        print(f"Skipped video details saved to: {log_path}")

    print("Preprocessing complete.")


if __name__ == '__main__':
    import argparse, os

    parser = argparse.ArgumentParser(
        description='Preprocess videos with MediaPipe Holistic (LSA64 / WLASL).'
    )
    parser.add_argument('--dataset', type=str, choices=['wlasl', 'lsa64'],
                        default='wlasl',
                        help="Dataset layout to process. 'wlasl' expects <video_dir>/<gloss>/<video_id>.mp4;"
                             " 'lsa64' expects <video_dir>/<class>/<file>.mp4")
    parser.add_argument('--video_dir', type=str, default='wlasl-complete/videos',
                        help="Root directory of videos.")
    parser.add_argument('--annotation_file', type=str, default='gcn/utils/WLASL_v0.3.json',
                        help="WLASL annotation JSON path (required for --dataset wlasl). Not used for lsa64.")
    parser.add_argument('--keypoint_output_dir', type=str, default='all_extractions/keypoints/WLASL_keypoints',
                        help='Directory to save (T,75,3) joint arrays (.npy).')
    parser.add_argument('--bone_output_dir', type=str, default='all_extractions/keypoints/WLASL_bones',
                        help='Directory to save (T,B,3) bone arrays (.npy).', )
    parser.add_argument('--max_len', type=int, default=128,
                        help='Pad/Truncate videos to this many frames.')
    parser.add_argument('--stride', type=int, default=1,
                        help='Temporal stride (subsample every stride-th frame).')
    parser.add_argument('--overwrite', action='store_true',
                        help='Recompute and overwrite existing .npy files.')
    # Optional: avoid MPL cache warnings (not required, but nice)
    parser.add_argument('--mplconfigdir', type=str, default=None,
                        help='If set, export MPLCONFIGDIR to a writable path to silence matplotlib cache warnings.')

    args = parser.parse_args()

    if args.dataset == 'wlasl' and not args.annotation_file:
        raise SystemExit("--annotation_file is required when --dataset wlasl")

    if args.mplconfigdir:
        os.environ['MPLCONFIGDIR'] = args.mplconfigdir

    process_dataset(
        dataset=args.dataset,
        video_dir=args.video_dir,
        annotation_file=args.annotation_file if args.dataset == 'wlasl' else '',
        keypoint_out=args.keypoint_output_dir,
        bone_out=args.bone_output_dir,
        max_len=args.max_len,
        stride=args.stride,
        overwrite=args.overwrite,
    )
