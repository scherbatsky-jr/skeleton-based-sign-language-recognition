import os
import json
from typing import List, Tuple, Optional, Sequence, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset

# ---- Augmentations: pass rng through for reproducibility ----
from .augmentations import (
    augment_spatial_rotate,
    augment_spatial_shear,
    augment_pose_variation,
    augment_horizontal_flip,
)

# ---- Bones from joints with MediaPipe topology (37 pose + 20 + 20 = 77) ----
def bones_from_joints_mediapipe(joints_75: np.ndarray) -> np.ndarray:
    try:
        import mediapipe as mp
        pose_pairs = sorted(list(mp.solutions.holistic.POSE_CONNECTIONS))
        hand_pairs = sorted(list(mp.solutions.holistic.HAND_CONNECTIONS))
    except Exception as e:
        raise RuntimeError(
            "MediaPipe not available to recompute bones. "
            "Install mediapipe or pre-generate bone .npy files. "
            f"Original error: {e}"
        )
    # Build edge index arrays for vectorized computation
    all_edges = pose_pairs + \
                [(a + 33, b + 33) for a, b in hand_pairs] + \
                [(a + 54, b + 54) for a, b in hand_pairs]
    src = np.array([a for a, _ in all_edges])
    dst = np.array([b for _, b in all_edges])
    T, V, C = joints_75.shape
    bones = np.zeros((T, len(all_edges), C), dtype=joints_75.dtype)
    bones[:, :, :2] = joints_75[:, src, :2] - joints_75[:, dst, :2]
    return bones

# ------------------------- Robustness corruptions (noise and occlusion) -------------------------

def _clip01_xy(skel: np.ndarray) -> np.ndarray:
    skel[..., 0] = np.clip(skel[..., 0], 0.0, 1.0)
    skel[..., 1] = np.clip(skel[..., 1], 0.0, 1.0)
    return skel


def apply_robustness_corruption(
    joints: np.ndarray,
    rng: np.random.Generator,
    spec: Optional[Dict[str, Any]]
) -> np.ndarray:
    """Apply synthetic corruptions to simulate degraded keypoint quality.

    This operates on already-extracted skeletons with fixed layout (T, V, 3).
    The tensor shape is preserved, consistent with the existing 75-joint and
    77-bone MediaPipe-derived training setup.

    Supported types:
      - gaussian_noise: add N(0, sigma) to x,y
      - dropout_joints: zero out a fraction of joints across all frames
      - dropout_frames: zero out a fraction of frames entirely
      - quantize: reduce x,y precision

    The function also accepts an alternative schema (enable, mode, noise_std, occlusion_prob) and maps it to the supported types internally.

    Notes:
      - z is left unchanged by default.
      - bones should be recomputed from the corrupted joints to preserve
        joint-bone consistency.
    """
    if not spec:
        return joints

    # Backward and forward compatible parsing.
    # Schema A (current dataset):
    #   enabled, types, severity, noise_sigma, joint_dropout_p, frame_dropout_p, quantize_levels
    # Schema B (used by wlasl_topk robustness sweep):
    #   enable, mode in {noise, occlusion, noise_occlusion}, noise_std, noise_prob,
    #   occlusion_prob, occlusion_mode
    if "enabled" not in spec and "enable" in spec:
        spec = dict(spec)
        spec["enabled"] = bool(spec.get("enable", False))

    if not bool(spec.get("enabled", False)):
        return joints

    # Convert schema B to schema A fields when needed
    if "mode" in spec and "types" not in spec:
        mode = str(spec.get("mode", "noise")).lower()
        types = []
        if mode in {"noise", "noise_occlusion"}:
            types.append("gaussian_noise")
        if mode in {"occlusion", "noise_occlusion"}:
            # joint dropout is the closest proxy for occlusion
            types.append("dropout_joints")
        spec = dict(spec)
        spec["types"] = types
        # Map parameters
        if "noise_std" in spec and "noise_sigma" not in spec:
            spec["noise_sigma"] = float(spec.get("noise_std", 0.0))
        if "occlusion_prob" in spec and "joint_dropout_p" not in spec:
            spec["joint_dropout_p"] = float(spec.get("occlusion_prob", 0.0))
        # Preserve occlusion mode from sweep schema (default to "conf").
        if "occlusion_mode" in spec and "dropout_mode" not in spec:
            spec["dropout_mode"] = str(spec.get("occlusion_mode", "conf")).lower()
        elif "dropout_mode" not in spec:
            spec["dropout_mode"] = "conf"
        # Keep severity at 1.0 unless explicitly provided
        if "severity" not in spec:
            spec["severity"] = 1.0

    out = joints.copy()
    types = spec.get("types", ["gaussian_noise"])
    if isinstance(types, str):
        types = [types]

    severity = float(spec.get("severity", 0.1))
    severity = max(0.0, min(1.0, severity))

    # Gaussian noise on x,y
    if "gaussian_noise" in types:
        base_sigma = float(spec.get("noise_sigma", 0.02))
        sigma = base_sigma * (0.25 + 0.75 * severity)
        n = rng.normal(0.0, sigma, size=out[..., :2].shape).astype(out.dtype)
        out[..., :2] = out[..., :2] + n

    # Joint dropout (occlusion proxy)
    if "dropout_joints" in types:
        base_p = float(spec.get("joint_dropout_p", 0.05))
        p = base_p * (0.25 + 0.75 * severity)
        p = max(0.0, min(0.95, p))

        T = out.shape[0]
        V = out.shape[1]

        # ---- Structured joint subsets (more realistic for SLR) ----
        # Supported: "hands" (default), "hands_arms", "all"
        # Assumes 75-joint layout: pose[0:33], left hand[33:54), right hand[54:75)
        subset = str(spec.get("occlusion_joints", "hands")).lower()
        hand_idx = np.arange(33, min(V, 75), dtype=np.int64)
        # Common pose indices for shoulders/elbows/wrists in MediaPipe pose (0..32)
        arm_pose_idx = np.array([11, 12, 13, 14, 15, 16], dtype=np.int64)
        arm_pose_idx = arm_pose_idx[arm_pose_idx < min(V, 33)]

        if subset in {"all"}:
            idx = np.arange(V, dtype=np.int64)
        elif subset in {"hands_arms", "arms_hands", "hands+arms"}:
            idx = np.unique(np.concatenate([hand_idx, arm_pose_idx], axis=0))
        else:
            # default: hands only
            idx = hand_idx

        # ---- Temporal structure ----
        # Supported: "iid" (per-frame, default), "burst" (contiguous segment)
        temporal = str(spec.get("occlusion_temporal", "iid")).lower()
        keep = np.ones((T, V), dtype=bool)

        if idx.size > 0:
            if temporal in {"burst", "segment"}:
                # Burst occlusion simulates transient detector failure over a contiguous time window.
                burst_frac = float(spec.get("occlusion_burst_frac", 0.2))
                burst_frac = max(0.01, min(1.0, burst_frac))
                L = max(1, int(round(T * burst_frac)))
                start = int(rng.integers(0, max(1, T - L + 1)))
                end = min(T, start + L)

                # Apply dropout only within the burst segment on the chosen joints.
                seg_keep = rng.random((end - start, idx.size)) > p
                keep[start:end, idx] = seg_keep
            else:
                # IID per-frame dropout on the chosen joints.
                keep[:, idx] = rng.random((T, idx.size)) > p

        # IMPORTANT: Avoid teleporting joints to (0,0), which creates a strong out-of-distribution artifact
        # and can collapse accuracy. Treat occlusion as missingness by default.
        # Supported modes:
        #   - "conf" / "confidence" / "zero": set confidence to 0 while keeping x,y unchanged
        #   - "xy_zero": set x,y,conf to 0 (legacy / harsher)
        mode = str(spec.get("dropout_mode", "conf")).lower()

        if out.shape[-1] >= 3:
            if mode in {"conf", "confidence", "zero"}:
                out[~keep, 2] = 0.0
            elif mode in {"xy_zero"}:
                out[~keep, :] = 0.0
            else:
                out[~keep, 2] = 0.0
        else:
            out[~keep, :] = 0.0

    # Frame dropout (temporal occlusion proxy)
    if "dropout_frames" in types:
        base_p = float(spec.get("frame_dropout_p", 0.02))
        p = base_p * (0.25 + 0.75 * severity)
        p = max(0.0, min(0.95, p))
        T = out.shape[0]
        keep = rng.random((T,)) > p
        out[~keep, :, :] = 0.0

    # Quantization on x,y
    if "quantize" in types:
        levels = int(spec.get("quantize_levels", 128))
        levels = max(8, levels)
        q = levels - 1
        out[..., :2] = np.round(out[..., :2] * q) / q

    if bool(spec.get("clip_xy_01", True)):
        out = _clip01_xy(out)

    return out

class WLASLDataset(Dataset):
    """
    Preprocessed skeleton dataset loader (WLASL/LSA64 schema).
    Expects WLASL-like JSON: [{'gloss': str, 'instances': [{'video_id': str, 'split': 'train'|'val'|'test'}]}]
    """
    def __init__(self,
                 config: dict,
                 split: str,
                 seed: int = 123,
                 assume_pre_norm: bool = True,
                 force_recompute_bones_after_aug: bool = True,
                 gloss_whitelist: Optional[List[str]] = None,
                 robustness: Optional[Dict[str, Any]] = None):
        super().__init__()
        self.keypoint_dir = config['data']['keypoint_dir']
        self.bone_dir     = config['data']['bone_dir']
        self.annotation_file = config['data'].get('annotation_file', '')
        self.num_classes  = config['data']['num_classes']
        self.max_len      = config['data']['max_len']
        self.num_joints   = config['data'].get('num_joints', 75)
        self.num_bones    = config['data'].get('num_bones', 77)
        self.split        = split

        self.augmentation_prob = config['training'].get('augmentation_prob', 0.8)
        self.assume_pre_norm = assume_pre_norm
        self.force_recompute_bones_after_aug = force_recompute_bones_after_aug
        self.gloss_whitelist = set(gloss_whitelist) if gloss_whitelist else None

        # Robustness corruptions (noise and occlusion) applied at sample level.
        # Intended for evaluation-time sensitivity analysis.
        self.robustness = robustness
        # Apply-to defaults to validation and test only.
        self.robustness_apply_splits = set((robustness or {}).get("apply_to", ["val", "test"]))
        self.robustness_deterministic = bool((robustness or {}).get("deterministic", True))
        self.robustness_seed = int((robustness or {}).get("seed", seed))

        self.rng = np.random.default_rng(seed)

        self.samples: List[Tuple[str, str, int, str]] = []  # (joint_path, bone_path, label_idx, video_id)
        self.gloss_to_idx: Dict[str, int] = {}
        self._load_data()

        # Sanity check one sample to catch config mismatches early
        if len(self.samples) > 0:
            jp, bp, _, vid = self.samples[0]
            J = np.load(jp)
            B = np.load(bp)
            assert J.ndim == 3 and J.shape[1] == self.num_joints, \
                f"[{vid}] joints shape {J.shape}, expected (*,{self.num_joints},C)"
            assert B.ndim == 3 and B.shape[1] == self.num_bones, \
                f"[{vid}] bones shape {B.shape}, expected (*,{self.num_bones},C)"

    # ------------------------- data loading -------------------------
    def _load_data(self):
        if not self.annotation_file:
            raise ValueError("annotation_file path is empty. Provide the JSON path in config['data']['annotation_file'].")

        with open(self.annotation_file, 'r') as f:
            content = json.load(f)

        # Restrict to top-K or a provided whitelist
        if self.gloss_whitelist:
            selected = [e for e in content if e['gloss'] in self.gloss_whitelist]
        else:
            selected = content[:self.num_classes]

        glosses = [e['gloss'] for e in selected]
        self.gloss_to_idx = {g: i for i, g in enumerate(glosses)}

        for entry in selected:
            gloss = entry['gloss']
            label = self.gloss_to_idx[gloss]
            for inst in entry.get('instances', []):
                if self.split.lower() != 'all':
                    if inst.get('split', 'train') != self.split:
                        continue
                # accept all instances when split == "all"
                vid = os.path.splitext(inst['video_id'])[0]
                jp  = os.path.join(self.keypoint_dir, f"{vid}.npy")
                bp  = os.path.join(self.bone_dir,     f"{vid}.npy")
                if os.path.exists(jp) and os.path.exists(bp):
                    self.samples.append((jp, bp, label, vid))
        # deterministic order for reproducibility
        self.samples.sort(key=lambda x: (x[2], x[3]))

    # ------------------------- dataset API -------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        joint_path, bone_path, label, video_id = self.samples[index]

        joints = np.load(joint_path).astype(np.float32)  # (T,75,3)
        bones  = np.load(bone_path).astype(np.float32)   # (T,77,3) expected

        # Shape guards (clear error messages with video_id)
        if joints.ndim != 3 or joints.shape[1] != self.num_joints:
            raise ValueError(f"[{video_id}] joints bad shape: {joints.shape} (expected (T,{self.num_joints},C))")
        if bones.ndim != 3 or bones.shape[1] != self.num_bones:
            # Auto-fix by recomputing bones from joints, if possible
            bones = bones_from_joints_mediapipe(joints).astype(np.float32)

        if not self.assume_pre_norm:
            joints = self._normalize(joints)

        # --- Random augmentation on joints (train only) ---
        if self.split == 'train' and self.rng.random() < self.augmentation_prob:
            aug = self.rng.choice(['rot', 'shear', 'pose', 'flip'])
            if aug == 'rot':
                joints = augment_spatial_rotate(joints, rng=self.rng)
            elif aug == 'shear':
                joints = augment_spatial_shear(joints, rng=self.rng)
            elif aug == 'pose':
                joints = augment_pose_variation(joints, rng=self.rng)
            elif aug == 'flip':
                joints = augment_horizontal_flip(joints, rng=self.rng)

            if self.force_recompute_bones_after_aug:
                bones = bones_from_joints_mediapipe(joints).astype(np.float32)

        # --- Robustness corruption (noise and occlusion), split-controlled ---
        if self.robustness and (self.split in self.robustness_apply_splits):
            # Deterministic corruption enables repeatable comparisons across epochs and runs.
            if self.robustness_deterministic:
                # Stable per-sample seed: base_seed + index + split offset
                split_off = {"train": 0, "val": 1_000_000, "test": 2_000_000}.get(self.split, 0)
                rng = np.random.default_rng(self.robustness_seed + int(index) + int(split_off))
            else:
                rng = self.rng
            joints = apply_robustness_corruption(joints, rng=rng, spec=self.robustness)
            # Maintain joint-bone consistency under corruption
            bones = bones_from_joints_mediapipe(joints).astype(np.float32)

        # pad/truncate + mask (True = padding)
        joints, mask = self._pad_truncate_with_mask(joints, self.max_len)
        bones,  _    = self._pad_truncate_with_mask(bones,  self.max_len)

        joints_t = torch.from_numpy(joints).float()  # (T,V,3)
        bones_t  = torch.from_numpy(bones).float()   # (T,B,3)
        label_t  = torch.tensor(label).long()
        mask_t   = torch.from_numpy(mask)            # (T,) bool

        return joints_t, bones_t, label_t, mask_t, video_id

    # ------------------------- helpers -------------------------
    @staticmethod
    def _normalize(skeleton: np.ndarray) -> np.ndarray:
        sk = skeleton.copy()
        origin = sk[:, 12:13, :2]
        sk[:, :, :2] = sk[:, :, :2] - origin
        l_sh = sk[:, 11, :2]
        r_sh = sk[:, 12, :2]
        dist = np.linalg.norm(l_sh - r_sh, axis=1, keepdims=True)
        dist[dist < 1e-6] = 1e-6
        sk[:, :, :2] = sk[:, :, :2] / dist[:, None, :]
        return sk

    @staticmethod
    def _pad_truncate_with_mask(x: np.ndarray, max_len: int):
        T = x.shape[0]
        if T >= max_len:
            return x[:max_len], np.zeros((max_len,), dtype=bool)
        pad = np.zeros((max_len - T, *x.shape[1:]), dtype=x.dtype)
        out = np.concatenate([x, pad], axis=0)
        mask = np.zeros((max_len,), dtype=bool)
        mask[T:] = True  # True = padding
        return out, mask

# ------------------------- Collate -------------------------
def wlasl_collate(batch: Sequence):
    joints, bones, labels, masks, vids = zip(*batch)
    return (torch.stack(joints, 0),  # [N,T,75,3]
            torch.stack(bones, 0),   # [N,T,77,3]
            torch.stack(labels, 0),  # [N]
            torch.stack(masks, 0),   # [N,T]
            list(vids))
