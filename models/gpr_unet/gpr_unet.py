import torch
import torch.nn as nn

from models.resmu_unet.resmu_unet import DecoderBlock, MKDCBlock, ResidualStage
from .components import SpadeDsffaFusion, TraceAwareModule


class GPRUNet(nn.Module):

    def __init__(
        self,
        in_channels=14,
        out_channels=3,
        base_channels=32,
        image_size=256,
        num_traces=72,
        fusion_channels=16,
        fusion_heads=4,
        attn_downsample=8,
        num_res_blocks=2,
    ):
        super().__init__()
        self.resolution = image_size
        self.num_stages = 4
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        mkdc_rates = [[1, 3, 7, 11], [1, 3, 7], [1, 3], [1]]

        # Keep interface compatible: fusion_heads/attn_downsample intentionally unused.
        self.enc_fusion_1 = SpadeDsffaFusion(
            feat_channels=channels[0],
            cond_channels=in_channels,
            fusion_channels=min(fusion_channels, channels[0]),
        )
        self.enc_fusion_2 = SpadeDsffaFusion(
            feat_channels=channels[1],
            cond_channels=in_channels,
            fusion_channels=min(fusion_channels, channels[1]),
        )

        self.enc_fuse_alpha_1 = 0.30
        self.enc_fuse_alpha_2 = 0.30

        # Trace-aware tail branch strength on the final decoder output.
        self.tail_trace_alpha = 0.20

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoders = nn.ModuleList()
        self.mkdc_blocks = nn.ModuleList()

        in_ch = in_channels
        for i in range(self.num_stages):
            out_stage_ch = channels[i]
            self.encoders.append(ResidualStage(in_ch, out_stage_ch, num_blocks=num_res_blocks))
            self.mkdc_blocks.append(MKDCBlock(out_stage_ch, rates=mkdc_rates[i]))
            in_ch = out_stage_ch

        bottleneck_ch = channels[-1] * 2
        self.bottleneck = ResidualStage(channels[-1], bottleneck_ch, num_blocks=max(1, num_res_blocks))

        self.decoders = nn.ModuleList()
        dec_in = bottleneck_ch
        for i in range(self.num_stages - 1, -1, -1):
            skip_ch = channels[i]
            out_stage_ch = channels[i]
            self.decoders.append(DecoderBlock(dec_in, skip_ch, out_stage_ch))
            dec_in = out_stage_ch

        self.tail_trace = TraceAwareModule(
            channels[0],
            channels[0],
            image_size=image_size,
            num_traces=num_traces,
        )

        self.out_conv = nn.Conv2d(channels[0], out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        if x.shape[-2] != x.shape[-1]:
            raise ValueError("Input must be square.")
        if x.shape[-1] != self.resolution:
            raise ValueError(f"Input size must be {self.resolution}x{self.resolution}.")

        semantic_cond = x
        h = x

        enc_feats = []
        for i, enc in enumerate(self.encoders):
            h = enc(h)
            if i == 0:
                h_fused = self.enc_fusion_1(h, semantic_cond)
                h = h + self.enc_fuse_alpha_1 * (h_fused - h)
            elif i == 1:
                h_fused = self.enc_fusion_2(h, semantic_cond)
                h = h + self.enc_fuse_alpha_2 * (h_fused - h)
            enc_feats.append(self.mkdc_blocks[i](h))
            if i != self.num_stages - 1:
                h = self.pool(h)

        h = self.bottleneck(self.pool(h))

        for i, dec in enumerate(self.decoders):
            skip = enc_feats[-1 - i]
            h = dec(h, skip)

        # Trace-aware residual branch on final decoder output.
        h_trace = self.tail_trace(h)
        h = h + self.tail_trace_alpha * (h_trace - h)

        return torch.tanh(self.out_conv(h))
