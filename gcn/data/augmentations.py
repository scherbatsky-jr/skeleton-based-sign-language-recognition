from typing import Optional
import numpy as np

# ---- MediaPipe 75-joint symmetric swap pairs ----
# Pose L/R pairs (MediaPipe Holistic indices 0..32)
_POSE_LR_SWAP = [
    (1, 4), (2, 5), (3, 6),      # eyes / ears
    (7, 8),                        # mouth corners
    (11, 12), (13, 14), (15, 16), # shoulders, elbows, wrists
    (17, 18), (19, 20), (21, 22), # pinky/index/thumb (pose)
    (23, 24), (25, 26), (27, 28), # hips, knees, ankles
    (29, 30), (31, 32),           # heels, foot index
]
# Left hand joints [33..53] <-> Right hand joints [54..74]
_HAND_LR_SWAP = [(33 + i, 54 + i) for i in range(21)]

# Combined swap map: index i -> swap_target[i]
_SWAP_IDX = np.arange(75, dtype=np.int64)
for a, b in _POSE_LR_SWAP + _HAND_LR_SWAP:
    _SWAP_IDX[a] = b
    _SWAP_IDX[b] = a

# ---- helper ----

def _rotate_points(points: np.ndarray, angle_rad: float, center: np.ndarray) -> np.ndarray:
    """Rotate 2D points around a center.
    points: (N, 2), center: (2,)
    """
    R = np.array([[np.cos(angle_rad), -np.sin(angle_rad)],
                  [np.sin(angle_rad),  np.cos(angle_rad)]], dtype=np.float32)
    return (points - center) @ R.T + center


def augment_spatial_rotate(skeleton: np.ndarray,
                           angle_range_deg = (-20.0, 20.0),
                           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Global 2D rotation around neck/right-shoulder (pose idx 12). Vectorized."""
    if skeleton.shape[0] == 0:
        return skeleton
    rng = rng or np.random.default_rng()
    angle_deg = rng.uniform(*angle_range_deg)
    angle_rad = np.deg2rad(angle_deg)
    R = np.array([[np.cos(angle_rad), -np.sin(angle_rad)],
                  [np.sin(angle_rad),  np.cos(angle_rad)]], dtype=np.float32)
    out = skeleton.copy()
    center = out[0, 12, :2]  # (2,)
    # Vectorized: apply to all frames and joints at once
    xy = out[:, :, :2].reshape(-1, 2)  # (T*V, 2)
    out[:, :, :2] = ((xy - center) @ R.T + center).reshape(out.shape[0], out.shape[1], 2)
    return out


def augment_spatial_shear(skeleton: np.ndarray,
                          shear_range = (-0.1, 0.1),
                          rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Global 2D shear around neck/right-shoulder (pose idx 12)."""
    if skeleton.shape[0] == 0:
        return skeleton
    rng = rng or np.random.default_rng()
    shx = rng.uniform(*shear_range)
    shy = rng.uniform(*shear_range)
    S = np.array([[1.0, shx], [shy, 1.0]], dtype=np.float32)
    out = skeleton.copy()
    origin = out[:, 12:13, :2].copy()  # (T,1,2)
    out[:, :, :2] = (out[:, :, :2] - origin) @ S.T + origin
    return out


def augment_pose_variation(skeleton: np.ndarray,
                           angle_range_deg = (-10.0, 10.0),
                           prob_of_change = 0.7,
                           rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Local elbow/wrist rotations to simulate signer articulation changes.
    Left arm:  shoulder(11) -> elbow(13) -> wrist(15) -> left hand (33..53)
    Right arm: shoulder(12) -> elbow(14) -> wrist(16) -> right hand (54..74)
    """
    if skeleton.shape[0] == 0:
        return skeleton
    rng = rng or np.random.default_rng()
    out = skeleton.copy()

    left =  {"elbow": 13, "wrist": 15, "hand": list(range(33, 54))}
    right = {"elbow": 14, "wrist": 16, "hand": list(range(54, 75))}

    for arm in (left, right):
        # elbow
        if rng.random() < prob_of_change:
            ang = np.deg2rad(rng.uniform(*angle_range_deg))
            centers = out[:, arm['elbow'], :2]
            idxs = [arm['wrist']] + arm['hand']
            for t in range(out.shape[0]):
                pts = out[t, idxs, :2]
                out[t, idxs, :2] = _rotate_points(pts, ang, centers[t])
        # wrist
        if rng.random() < prob_of_change:
            ang = np.deg2rad(rng.uniform(*angle_range_deg))
            centers = out[:, arm['wrist'], :2]
            idxs = arm['hand']
            for t in range(out.shape[0]):
                pts = out[t, idxs, :2]
                out[t, idxs, :2] = _rotate_points(pts, ang, centers[t])
    return out


def augment_horizontal_flip(skeleton: np.ndarray,
                            rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Mirror across the vertical axis (x -> -x) and swap left/right joint indices.
    Assumes skeleton is already centered (normalized). Swaps:
      - Pose L/R pairs (eyes, shoulders, elbows, wrists, hips, knees, ankles, feet)
      - Left hand [33..53] <-> Right hand [54..74]
    """
    if skeleton.shape[0] == 0:
        return skeleton
    out = skeleton.copy()
    out[:, :, 0] *= -1.0
    # Swap left/right joint indices so anatomy stays consistent
    out = out[:, _SWAP_IDX, :]
    return out
