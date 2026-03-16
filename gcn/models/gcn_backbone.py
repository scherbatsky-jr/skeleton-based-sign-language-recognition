import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.graph_layout import Graph

class TCN_GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A, kernel_size=9, stride=1, dropout=0.1):
        super().__init__()
        self.gcn1 = GCN_unit(in_channels, out_channels, A)
        pad = (kernel_size - 1) // 2
        self.tcn1 = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (kernel_size, 1), (stride, 1), (pad, 0), bias=False),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        # residual branch
        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [N, C, T, V]
        res = self.residual(x)
        x = self.tcn1(self.gcn1(x))
        return self.relu(x + res)

class GCN_unit(nn.Module):
    def __init__(self, in_channels, out_channels, A, coff_embedding=4):
        super().__init__()
        inter_channels = max(1, out_channels // coff_embedding)
        self.inter_c = inter_channels
        # learnable adjacency (partial)
        self.PA = nn.Parameter(torch.from_numpy(A.astype(np.float32)))
        nn.init.constant_(self.PA, 1e-6)
        self.A = nn.Parameter(torch.from_numpy(A.astype(np.float32)), requires_grad=False)
        self.num_subset = A.shape[0]

        self.conv_a = nn.ModuleList([nn.Conv2d(in_channels, inter_channels, 1, bias=False) for _ in range(self.num_subset)])
        self.conv_b = nn.ModuleList([nn.Conv2d(in_channels, inter_channels, 1, bias=False) for _ in range(self.num_subset)])
        self.conv_d = nn.ModuleList([nn.Conv2d(in_channels, out_channels, 1, bias=False) for _ in range(self.num_subset)])

        self.bn = nn.BatchNorm2d(out_channels)
        self.softmax = nn.Softmax(dim=-2)

    def forward(self, x):
        # x: [N, C, T, V]
        N, C, T, V = x.size()
        A = self.A + self.PA  # [K, V, V]
        y = 0
        for i in range(self.num_subset):
            # theta, phi projections
            theta = self.conv_a[i](x).permute(0, 3, 1, 2).contiguous().view(N, V, self.inter_c * T)  # [N,V,CT']
            phi   = self.conv_b[i](x).view(N, self.inter_c * T, V)                                   # [N,CT',V]
            attn  = torch.matmul(theta, phi) / max(1, theta.size(-1))                                # [N,V,V]
            attn  = self.softmax(attn) + A[i]                                                        # add skeleton prior
            x_    = x.view(N, C * T, V)
            z     = self.conv_d[i](torch.matmul(x_, attn).view(N, C, T, V))
            y     = z if isinstance(y, int) else (y + z)
        y = self.bn(y)
        return y

class GCN_Backbone(nn.Module):
    """
    Two-stream friendly GCN backbone block stack.
    Input : [N, T, V, C_in]
    Output: [N, C_out, T, V]
    """
    def __init__(self, in_channels, block_channels, num_joints, temporal_kernel_size=9, dropout=0.1,
                 layout='mediapipe_holistic', strategy='spatial'):
        super().__init__()
        self.graph = Graph(layout=layout, strategy=strategy, num_node=num_joints)
        A = self.graph.A  # [K,V,V]

        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        layers = []
        # first block
        layers.append(TCN_GCN_unit(in_channels, block_channels[0], A, kernel_size=temporal_kernel_size, dropout=dropout))
        # remaining blocks
        for i in range(1, len(block_channels)):
            layers.append(TCN_GCN_unit(block_channels[i-1], block_channels[i], A, kernel_size=temporal_kernel_size, dropout=dropout))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        # x: [N, T, V, C_in]
        N, T, V, C = x.shape
        x = x.permute(0, 2, 3, 1).contiguous().view(N, V * C, T)  # [N, VC, T]
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous()   # [N, C, T, V]
        for layer in self.layers:
            x = layer(x)                                          # [N, C_out, T, V]
        return x
