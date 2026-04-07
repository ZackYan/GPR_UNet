import torch
import torch.nn as nn
import torch.nn.functional as F


class SPADELite(nn.Module):
    """
    Lightweight SPADE-like conditioning:
    normalize feature and modulate with scale/bias generated from semantic map.
    """

    def __init__(self, feat_channels, cond_channels, hidden_channels=32):
        super().__init__()
        self.norm = nn.InstanceNorm2d(feat_channels, affine=False)
        self.shared = nn.Sequential(
            nn.Conv2d(cond_channels, hidden_channels, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.gamma = nn.Conv2d(hidden_channels, feat_channels, 3, 1, 1, bias=True)
        self.beta = nn.Conv2d(hidden_channels, feat_channels, 3, 1, 1, bias=True)

    def forward(self, feat, cond):
        cond = F.interpolate(cond, size=feat.shape[-2:], mode="nearest")
        h = self.shared(cond)
        gamma = self.gamma(h)
        beta = self.beta(h)
        return self.norm(feat) * (1.0 + gamma) + beta


class SimAM(nn.Module):
    """
    Parameter-free attention (SimAM).
    """

    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x):
        n = max(x.shape[2] * x.shape[3] - 1, 1)
        x_mu = x - x.mean(dim=[2, 3], keepdim=True)
        v = (x_mu.pow(2).sum(dim=[2, 3], keepdim=True) / n) + self.e_lambda
        y = x_mu.pow(2) / (4.0 * v) + 0.5
        return x * torch.sigmoid(y)


class DSFFA(nn.Module):
    """
    Dual-Stream Feature Fusion Attention:
    apply lightweight attention to each stream and then fuse adaptively.
    """

    def __init__(self, channels):
        super().__init__()
        self.a1 = SimAM()
        self.a2 = SimAM()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x1, x2):
        x1 = self.a1(x1)
        x2 = self.a2(x2)
        g = self.gate(torch.cat([x1, x2], dim=1))
        fused = g * x1 + (1.0 - g) * x2
        return self.out(fused)


class SpadeDsffaFusion(nn.Module):
    def __init__(self, feat_channels, cond_channels, fusion_channels=16):
        super().__init__()
        self.proj = nn.Conv2d(feat_channels, fusion_channels * 2, 1, 1, 0, bias=True)
        self.stream_a = nn.Sequential(
            nn.Conv2d(fusion_channels, fusion_channels, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.stream_b = nn.Sequential(
            nn.Conv2d(fusion_channels, fusion_channels, 3, 1, 1, bias=True),
            nn.ReLU(inplace=True),
        )
        self.spade_a = SPADELite(fusion_channels, cond_channels, hidden_channels=fusion_channels * 2)
        self.spade_b = SPADELite(fusion_channels, cond_channels, hidden_channels=fusion_channels * 2)
        self.dsffa = DSFFA(fusion_channels)
        self.restore = nn.Conv2d(fusion_channels, feat_channels, 1, 1, 0, bias=True)

    def forward(self, feat, semantic_cond):
        m = self.proj(feat)
        a, b = torch.chunk(m, 2, dim=1)
        a = self.stream_a(a)
        b = self.stream_b(b)
        a = self.spade_a(a, semantic_cond)
        b = self.spade_b(b, semantic_cond)
        fused = self.dsffa(a, b)
        return feat + self.restore(fused)


class _ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=5, s=1, p=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TraceAwareModule(nn.Module):
    """
    Trace-aware refinement module for final decoder features.
    """

    def __init__(self, in_channels, out_channels, image_size=256, num_traces=72):
        super().__init__()
        mid = max(out_channels // 2, 16)
        self.image_size = image_size
        self.num_traces = num_traces
        self.conv_stack = nn.Sequential(
            _ConvBNReLU(in_channels, mid, k=5, s=1, p=2),
            _ConvBNReLU(mid, mid, k=5, s=1, p=2),
            _ConvBNReLU(mid, out_channels, k=5, s=1, p=2),
            _ConvBNReLU(out_channels, out_channels, k=5, s=1, p=2),
            _ConvBNReLU(out_channels, out_channels, k=5, s=1, p=2),
        )

        h = image_size
        self.trace_fc = nn.Sequential(
            nn.Linear(h, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
            nn.Linear(h, h),
            nn.BatchNorm1d(h),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b, _, h, w = x.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(f"TraceAwareModule expects {self.image_size}x{self.image_size}, got {h}x{w}.")
        f = self.conv_stack(x)
        b, e, h, w = f.shape

        if w != self.num_traces:
            f_trace = F.interpolate(f, size=(h, self.num_traces), mode="bilinear", align_corners=False)
        else:
            f_trace = f

        t = f_trace.permute(0, 3, 1, 2).reshape(b * self.num_traces * e, h)
        t = self.trace_fc(t)
        g = t.reshape(b, self.num_traces, e, h).permute(0, 2, 3, 1)
        if self.num_traces != w:
            g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
        return g
