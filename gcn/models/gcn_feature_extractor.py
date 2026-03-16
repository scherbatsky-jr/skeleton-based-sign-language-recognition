# models/gcn_feature_extractor.py
import torch
import torch.nn as nn
import math
from .gcn_backbone import GCN_Backbone

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [T,1,D]
        self.register_buffer('pe', pe)

    def forward(self, x):  # x: [T,N,D]
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)

class GCNFeatureExtractor(nn.Module):
    """
    Two-stream GCN + Transformer feature extractor.
    - Proper temporal masking (True = pad)
    - Masked temporal mean pooling
    - Returns UNNORMALIZED embeddings (normalize only in prototype eval)
    """
    def __init__(self, config):
        super().__init__()
        self.debug_nan_check = config.get('model', {}).get('debug_nan_check', False)
        num_joints   = config['data']['num_joints']
        num_bones    = config['data']['num_bones']
        in_channels  = config['data']['in_channels']
        gcn_channels = config['model']['gcn']['block_channels']
        gcn_dropout  = config['model']['gcn']['dropout']
        gcn_kernel   = config['model']['gcn']['temporal_kernel_size']

        tf_hidden = config['model']['transformer']['hidden_dim']
        tf_heads  = config['model']['transformer']['num_heads']
        tf_layers = config['model']['transformer']['num_layers']
        tf_drop   = config['model']['transformer']['dropout']

        self.gcn_joint = GCN_Backbone(in_channels, gcn_channels, num_joints, gcn_kernel, gcn_dropout)
        self.gcn_bone  = GCN_Backbone(in_channels, gcn_channels, num_bones,  gcn_kernel, gcn_dropout)

        self.pos_encoder = PositionalEncoding(tf_hidden, tf_drop)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=tf_hidden, nhead=tf_heads,
            dim_feedforward=tf_hidden * 4, dropout=tf_drop, batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=tf_layers)

        # Small MLP projection head (helps supervised + metric learning)
        self.embedding_head = nn.Sequential(
            nn.Linear(tf_hidden, tf_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(tf_hidden, tf_hidden),
        )

    def forward(self, x_joint, x_bone, src_key_padding_mask=None, stream: str = "joint_bone"):
        """
        x_joint: [N,T,V,3]
        x_bone : [N,T,B,3]
        src_key_padding_mask: [N,T] bool (True = padding); optional
        stream: one of {"joint", "bone", "joint_bone"}. Controls modality fusion for true stream ablations.
        returns: embeddings [N,D] (UNNORMALIZED)
        """
        if stream is None:
            stream = "joint_bone"
        if stream not in {"joint", "bone", "joint_bone"}:
            raise ValueError(f"Invalid stream={stream}. Expected 'joint', 'bone', or 'joint_bone'.")

        # NOTE: Input sanitization (_sanitize_feats) is handled by the caller
        # (training loop / eval functions) to avoid double clamping.

        # ---- Stream-specific GCNs ----
        pooled_joint = None
        pooled_bone = None

        if stream in {"joint", "joint_bone"}:
            feat_joint = self.gcn_joint(x_joint)  # [N,C,T,Vj]
            if self.debug_nan_check and (torch.isnan(feat_joint).any() or torch.isinf(feat_joint).any()):
                raise RuntimeError("NaN/Inf detected after gcn_joint")
            pooled_joint = feat_joint.mean(dim=3)  # [N,C,T]

        if stream in {"bone", "joint_bone"}:
            feat_bone = self.gcn_bone(x_bone)  # [N,C,T,Vb]
            if self.debug_nan_check and (torch.isnan(feat_bone).any() or torch.isinf(feat_bone).any()):
                raise RuntimeError("NaN/Inf detected after gcn_bone")
            pooled_bone = feat_bone.mean(dim=3)  # [N,C,T]

        # ---- True ablation fusion (no contribution from disabled stream) ----
        if stream == "joint":
            x = pooled_joint
        elif stream == "bone":
            x = pooled_bone
        else:
            x = pooled_joint + pooled_bone

        x = x.permute(2, 0, 1)                 # [T,N,C]

        # ---- Positional enc + Transformer w/ mask ----
        # Ensure mask shape/device correctness
        mask = None
        if src_key_padding_mask is not None:
            # expected [N,T] with True = pad
            assert src_key_padding_mask.ndim == 2, f"mask ndim={src_key_padding_mask.ndim}, expected 2"
            assert src_key_padding_mask.shape[0] == x.shape[1] and src_key_padding_mask.shape[1] == x.shape[0], \
                f"mask shape {src_key_padding_mask.shape} incompatible with x [T,N,C]={x.shape}"
            mask = src_key_padding_mask.to(dtype=torch.bool, device=x.device)

        x = self.pos_encoder(x)                                   # [T,N,C]
        x = self.transformer_encoder(x, src_key_padding_mask=mask)# [T,N,C]

        if self.debug_nan_check and (torch.isnan(x).any() or torch.isinf(x).any()):
            raise RuntimeError("NaN/Inf detected after transformer_encoder")

        # ---- Masked temporal mean pooling ----
        if mask is not None:
            valid = (~mask).float()         # [N,T]
            xN = x.permute(1, 0, 2)         # [N,T,C]
            denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0) # [N,1]
            pooled = (xN * valid.unsqueeze(-1)).sum(dim=1) / denom
        else:
            pooled = x.mean(dim=0)          # [N,C]

        # ---- Projection head ----
        emb = self.embedding_head(pooled)    # [N,D]
        # IMPORTANT: Do NOT L2-normalize here; keep raw for supervised head.
        return emb
