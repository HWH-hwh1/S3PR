import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

try:
    from mamba_ssm import Mamba
except ImportError:
    print("please install mamba_ssm: pip install mamba-ssm")



class S3PR_EAPR(nn.Module):
    def __init__(self,
                 dim=46,
                 num_blocks=[1, 2, 2],
                 num_refinement_blocks=2,
                 heads=[1, 2, 4],
                 ffn_expansion_factor=2,
                 splits=[4, 2, 1],
                 num_in_ch=1):
        super(S3PR_EAPR, self).__init__()


        dim1 = dim
        dim2 = int(dim * 2 ** 1)
        dim3 = int(dim * 2 ** 2)


        self.spectral_filter = LearnableSpectralFilter(480, 640)


        self.conv = nn.Conv2d(num_in_ch, dim1, 3, 1, 1)
        self.frontend_filter = HF_RAF_Module(in_channels=num_in_ch, num_features=dim, num_blocks=2)

        # Encoder Level 1
        self.encoder_level1 = nn.Sequential(*[TransformerBlock0(
            dim=dim1, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, split=splits[0])
            for i in range(num_blocks[0])])

        # Encoder Level 2
        self.down1_2 = Downsample(dim1)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock0(
            dim=dim2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, split=splits[1])
            for i in range(num_blocks[1])])

        # Latent Level 3 (Shared Bottleneck)
        self.down2_3 = Downsample(dim2)
        self.latent = nn.Sequential(*[MambaTransformerBlock(
            dim=dim3, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, split=splits[2])
            for i in range(num_blocks[2])])



        # Decoder Level 2 (Phase)
        self.up3_2_phase = Upsample(dim3)

        self.reduce_chan_level2_phase = nn.Conv2d(dim2 + dim2, dim2, kernel_size=1)
        self.decoder_level2_phase = nn.Sequential(*[TransformerBlock0(
            dim=dim2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, split=splits[1])
            for i in range(num_blocks[1])])

        # Decoder Level 1 (Phase)
        self.up2_1_phase = Upsample(dim2)
        # Cat 后 dim1 + dim1 = 2*dim1
        self.reduce_chan_level1_phase = nn.Conv2d(dim1 + dim1, dim1, kernel_size=1)
        self.decoder_level1_phase = nn.Sequential(*[TransformerBlock0(
            dim=dim1, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, split=splits[0])
            for i in range(num_blocks[0])])

        # Refinement (Phase)
        self.refinement_phase = nn.Sequential(*[TransformerBlock0(
            dim=dim1, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, split=splits[0])
            for i in range(num_refinement_blocks)])

        # Output Head (Phase)
        self.output_phase = nn.Conv2d(dim1, 2, 3, 1, 1)




        self.up3_2_order = Upsample(dim3)

        self.reduce_chan_level2_order = nn.Conv2d(dim2 + dim2, dim2, kernel_size=1)
        self.decoder_level2_order = nn.Sequential(*[TransformerBlock0(
            dim=dim2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, split=splits[1])
            for i in range(num_blocks[1])])


        self.up2_1_order = Upsample(dim2)

        self.reduce_chan_level1_order = nn.Conv2d(dim1 + dim1, dim1, kernel_size=1)
        self.decoder_level1_order = nn.Sequential(*[TransformerBlock0(
            dim=dim1, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, split=splits[0])
            for i in range(num_blocks[0])])

        # Refinement (Order)
        self.refinement_order = nn.Sequential(*[TransformerBlock0(
            dim=dim1, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, split=splits[0])
            for i in range(num_refinement_blocks)])

        # Output Head (Order)
        self.output_order = nn.Conv2d(dim1, 1, 3, 1, 1)

        self.phase2order = PhaseToOrderGuidance(dim1)




    def forward(self, x):

        index = (x.detach() > 0).float()
        x = self.spectral_filter(x)
        x = x * index

        x = self.frontend_filter(x)

        # ---------------------------
        # Shared Encoder Forward
        # ---------------------------
        inp_enc_level1 = self.conv(x)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)  # Skip 1

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)  # Skip 2

        inp_enc_level3 = self.down2_3(out_enc_level2)
        latent = self.latent(inp_enc_level3)  # Shared Bottleneck

        # ---------------------------
        # Decoder Branch A: Phase (Sin, Cos)
        # ---------------------------
        inp_dec_l2_phase = self.up3_2_phase(latent)

        inp_dec_l2_phase = torch.cat([inp_dec_l2_phase, out_enc_level2], 1)
        inp_dec_l2_phase = self.reduce_chan_level2_phase(inp_dec_l2_phase)
        out_dec_l2_phase = self.decoder_level2_phase(inp_dec_l2_phase)

        inp_dec_l1_phase = self.up2_1_phase(out_dec_l2_phase)

        inp_dec_l1_phase = torch.cat([inp_dec_l1_phase, out_enc_level1], 1)
        inp_dec_l1_phase = self.reduce_chan_level1_phase(inp_dec_l1_phase)
        out_dec_l1_phase = self.decoder_level1_phase(inp_dec_l1_phase)

        out_refine_phase = self.refinement_phase(out_dec_l1_phase)
        out_phase = self.output_phase(out_refine_phase)  # [B, 2, H, W]


        # ---------------------------
        # Decoder Branch B: Order (K)
        # ---------------------------
        inp_dec_l2_order = self.up3_2_order(latent)
        inp_dec_l2_order = torch.cat([inp_dec_l2_order, out_enc_level2], 1)
        inp_dec_l2_order = self.reduce_chan_level2_order(inp_dec_l2_order)
        out_dec_l2_order = self.decoder_level2_order(inp_dec_l2_order)

        inp_dec_l1_order = self.up2_1_order(out_dec_l2_order)
        inp_dec_l1_order = torch.cat([inp_dec_l1_order, out_enc_level1], 1)
        inp_dec_l1_order = self.reduce_chan_level1_order(inp_dec_l1_order)
        out_dec_l1_order = self.decoder_level1_order(inp_dec_l1_order)



        phase_feat = out_refine_phase.detach()

        phase_guidance = self.phase2order(phase_feat)


        out_refine_order = self.refinement_order(
            out_dec_l1_order + phase_guidance
        )



        out_order = self.output_order(out_refine_order)  # [B, 1, H, W]


        return torch.cat([out_phase, out_order], dim=1)



class LineFrequency(nn.Module):
    def __init__(self, dim, num_heads, split):
        super(LineFrequency, self).__init__()
        self.split = split
        self.q = nn.Sequential(nn.Conv2d(dim, dim, 1), nn.Conv2d(dim, dim, 3, 1, 1, groups=dim))
        self.conva = nn.Conv2d(dim // 2, dim // 2, 1, groups=num_heads, bias=False)
        self.convb = nn.Conv2d(dim // 2, dim // 2, 1, groups=num_heads, bias=False)
        self.convc = nn.Conv2d(dim // 2, dim // 2, 1, groups=num_heads, bias=False)
        self.convd = nn.Conv2d(dim // 2, dim // 2, 1, groups=num_heads, bias=False)
        self.project_out = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q1, q2 = self.q(x).chunk(2, dim=1)
        q1 = rearrange(q1, 'b c h (s w) -> (b s) c h w', s=self.split)
        q2 = rearrange(q2, 'b c (s h) w -> (b s) c h w', s=self.split)
        q1 = torch.fft.rfft(q1, dim=-1, norm='ortho')
        q2 = torch.fft.rfft(q2, dim=-2, norm='ortho')
        out1_real = self.conva(q1.real) - self.convb(q1.imag)
        out1_imag = self.convb(q1.real) + self.conva(q1.imag)
        out2_real = self.convc(q2.real) - self.convd(q2.imag)
        out2_imag = self.convd(q2.real) + self.convc(q2.imag)
        out1 = torch.fft.irfft(torch.complex(out1_real, out1_imag), dim=-1, norm='ortho')
        out2 = torch.fft.irfft(torch.complex(out2_real, out2_imag), dim=-2, norm='ortho')
        out1 = rearrange(out1, '(b s) c h w->b c h (s w)', s=self.split)
        out2 = rearrange(out2, '(b s) c h w->b c (s h) w', s=self.split)
        out = self.project_out(torch.cat([out1, out2], dim=1))
        return out


# WSA
class WindowAttention(nn.Module):
    def __init__(self, dim, heads=1, wsize=8, shift=True):
        super().__init__()
        self.qkv = nn.Conv2d(dim, 3 * dim, 1)
        self.wsize = wsize
        self.scale = (dim // heads) ** -0.5
        self.shift = shift
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=1)
        if self.shift:
            q = torch.roll(q, shifts=(-self.wsize // 2, -self.wsize // 2), dims=(2, 3))
            k = torch.roll(k, shifts=(-self.wsize // 2, -self.wsize // 2), dims=(2, 3))
            v = torch.roll(v, shifts=(-self.wsize // 2, -self.wsize // 2), dims=(2, 3))
        q = rearrange(q, 'b (hed c) (h dh) (w dw)->(b h w) hed (dh dw) c', dh=self.wsize, dw=self.wsize, hed=self.heads)
        k = rearrange(k, 'b (hed c) (h dh) (w dw)->(b h w) hed (dh dw) c', dh=self.wsize, dw=self.wsize, hed=self.heads)
        v = rearrange(v, 'b (hed c) (h dh) (w dw)->(b h w) hed (dh dw) c', dh=self.wsize, dw=self.wsize, hed=self.heads)
        atn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        atn = self.softmax(atn)
        y = torch.matmul(atn, v)
        y = rearrange(y, '(b h w) hed (dh dw) c->b (hed c) (h dh) (w dw)', h=h // self.wsize, w=w // self.wsize,
                      dh=self.wsize, dw=self.wsize)
        if self.shift:
            y = torch.roll(y, shifts=(self.wsize // 2, self.wsize // 2), dims=(2, 3))
        y = self.proj(y)
        return y


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, 1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)



class MLP(nn.Module):
    def __init__(self, dim, ratio=2):
        super(MLP, self).__init__()
        expandim = int(dim * ratio)
        self.proj1 = nn.Conv2d(dim, expandim, 1)
        self.conv = nn.Conv2d(expandim, expandim, 3, 1, 1, groups=expandim)
        self.projout = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        x = self.proj1(x)
        x1, x2 = self.conv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.projout(x)
        return x


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        h, w = x.shape[-2:]
        x = to_3d(x)
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
        return to_4d(x, h, w)





class SS2D_MambaLayer(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        if Mamba is None:
            raise ImportError("Mamba not installed. Please install mamba-ssm.")

        self.dim = dim


        self.local_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.GroupNorm(1, dim),  # LayerNorm for C channels
            nn.SiLU()
        )

        # 2. Mamba 核心层
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )

        self.norm = nn.LayerNorm(dim)


        self.fusion_linear = nn.Linear(dim * 4, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(0.05)

    def forward_scan(self, x, H, W):

        B, L, C = x.shape


        x_2d = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)

        x_h_f = x

        x_h_b = torch.flip(x, dims=[1])

        x_v = rearrange(x_2d, 'b c h w -> b c w h')
        x_v_f = rearrange(x_v, 'b c w h -> b (w h) c')

        x_v_b = torch.flip(x_v_f, dims=[1])


        x_all = torch.cat([x_h_f, x_h_b, x_v_f, x_v_b], dim=0)  # [4B, L, C]


        y_all = self.mamba(x_all)  # [4B, L, C]


        y_h_f, y_h_b, y_v_f, y_v_b = y_all.chunk(4, dim=0)


        y_h_b = torch.flip(y_h_b, dims=[1])
        y_v_b = torch.flip(y_v_b, dims=[1])


        y_v_f = rearrange(y_v_f, 'b (w h) c -> b c w h', w=W, h=H)
        y_v_f = rearrange(y_v_f, 'b c w h -> b (h w) c')

        y_v_b = rearrange(y_v_b, 'b (w h) c -> b c w h', w=W, h=H)
        y_v_b = rearrange(y_v_b, 'b c w h -> b (h w) c')

        out = torch.cat([y_h_f, y_h_b, y_v_f, y_v_b], dim=-1)
        out = self.fusion_linear(out)

        return out

    def forward(self, x):

        B, C, H, W = x.shape


        residual = x
        x = self.local_conv(x)
        x = x + residual


        x_in = rearrange(x, 'b c h w -> b (h w) c')
        x_in = self.norm(x_in)


        out = self.forward_scan(x_in, H, W)


        out = self.out_proj(out)
        out = self.dropout(out)


        out = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)

        return out


class AdaptiveFeatureFusion(nn.Module):


    def __init__(self, dim):
        super().__init__()

        self.w = nn.Sequential(
            nn.Conv2d(dim * 2, dim // 2, kernel_size=1),
            nn.ReLU(True),
            nn.Conv2d(dim // 2, 2, kernel_size=1),
            nn.Softmax(dim=1)
        )

    def forward(self, x1, x2):

        feats = torch.cat([x1, x2], dim=1)
        weights = self.w(feats)

        w1, w2 = weights.chunk(2, dim=1)
        return x1 * w1 + x2 * w2


class MambaTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, split=4):
        super().__init__()


        self.norm_mamba = LayerNorm(dim)
        self.mixer_global = SS2D_MambaLayer(dim)


        self.norm_attn = LayerNorm(dim)
        self.attn_local = WindowAttention(dim, num_heads, 8, shift=False)


        self.fusion = AdaptiveFeatureFusion(dim)

        # 4. FFN
        self.norm_ffn = LayerNorm(dim)
        self.ffn = MLP(dim, ffn_expansion_factor)

    def forward(self, x):
        residual = x


        # Path 1: Global Context
        x_global = self.mixer_global(self.norm_mamba(x))

        # Path 2: Local Context
        x_local = self.attn_local(self.norm_attn(x))


        x_mixed = self.fusion(x_global, x_local)


        x = residual + x_mixed

        # FFN
        x = x + self.ffn(self.norm_ffn(x))

        return x








class CoordinateAttention(nn.Module):
    def __init__(self, inp, reduction=32):
        super(CoordinateAttention, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        return x * torch.sigmoid(self.conv_h(x_h)) * torch.sigmoid(self.conv_w(x_w))

class EdgeAwareResBlock(nn.Module):

    def __init__(self, channels):
        super(EdgeAwareResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.LeakyReLU(0.1, inplace=True)
        # 膨胀卷积扩展条纹感受野
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.ca = CoordinateAttention(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.ca(out)
        return out + residual


class TransformerBlock0(nn.Module):


    def __init__(self, dim, num_heads, ffn_expansion_factor, split=4):
        super(TransformerBlock0, self).__init__()
        self.edge_refiner = EdgeAwareResBlock(dim)

        self.norm1 = LayerNorm(dim)
        self.attn1 = LineFrequency(dim, num_heads, split)
        self.norm2 = LayerNorm(dim)
        self.ffn2 = MLP(dim, ffn_expansion_factor)
        self.norm3 = LayerNorm(dim)
        self.attn3 = WindowAttention(dim, num_heads, 8, False)
        self.norm4 = LayerNorm(dim)
        # self.ffn4 = MLP(dim, ffn_expansion_factor)

    def forward(self, x):
        x = self.edge_refiner(x)
        x = x + self.attn1(self.norm1(x))
        x = x + self.ffn2(self.norm2(x))
        x = x + self.attn3(self.norm3(x))
        # x = x + self.ffn4(self.norm4(x))
        return x


class HF_RAF_Module(nn.Module):


    def __init__(self, in_channels=1, out_channels=1, num_features=128, num_blocks=4):
        super(HF_RAF_Module, self).__init__()


        self.head_conv = nn.Sequential(
            nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True)
        )

        self.body = nn.Sequential(
            *[EdgeAwareResBlock(num_features) for _ in range(num_blocks)]
        )


        self.edge_conv = nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1, bias=False)
        self.init_laplacian_kernel()


        self.fusion = nn.Conv2d(num_features * 2, num_features, kernel_size=1)


        self.tail_conv = nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1)

    def init_laplacian_kernel(self):

        kernel = torch.tensor([[-1, -1, -1],
                               [-1, 8, -1],
                               [-1, -1, -1]], dtype=torch.float32)
        kernel = kernel.reshape(1, 1, 3, 3).repeat(self.edge_conv.out_channels, self.edge_conv.in_channels, 1, 1)


    def forward(self, x):
        # x: [Batch, Channel, Height, Width] (High Resolution)


        features = self.head_conv(x)
        refined_features = self.body(features)


        refined_features = refined_features + features


        edge_features = self.edge_conv(x)


        combined = torch.cat([refined_features, edge_features], dim=1)
        combined = self.fusion(combined)


        residual_img = self.tail_conv(combined)

        return x + residual_img




class PhaseToOrderGuidance(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim, dim, 1)
        )

    def forward(self, phase_feat):
        return self.proj(phase_feat)


class LearnableSpectralFilter(nn.Module):
    def __init__(self, h, w):
        super().__init__()
        self.h = h
        self.w = w

        self.freq_mask = nn.Parameter(torch.ones(h, w // 2 + 1, dtype=torch.float32))

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        fft_x = torch.fft.rfft2(x, norm='ortho')

        mask = torch.sigmoid(self.freq_mask).unsqueeze(0).unsqueeze(0)
        fft_x = fft_x * mask

        return torch.fft.irfft2(fft_x, norm='ortho', s=(H, W))

