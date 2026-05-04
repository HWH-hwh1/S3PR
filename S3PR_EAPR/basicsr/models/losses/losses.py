
import torch
from torch import nn as nn
from torch.nn import functional as F
import numpy as np

from basicsr.models.losses.loss_util import weighted_loss
from torchvision import transforms
_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@weighted_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')

@weighted_loss
def nll_loss(pred, target):
    return F.nll_loss(pred, target, reduction='none')


# @weighted_loss
# def charbonnier_loss(pred, target, eps=1e-12):
#     return torch.sqrt((pred - target)**2 + eps)
class FFTLoss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(FFTLoss, self).__init__()
        self.loss_weight = loss_weight
        self.criterion = torch.nn.L1Loss(reduction=reduction)

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred)
        target_fft = torch.fft.rfft2(target)

        pred_fft = torch.stack([pred_fft.real, pred_fft.imag], dim=-1)
        target_fft = torch.stack([target_fft.real, target_fft.imag], dim=-1)

        return self.loss_weight * self.criterion(pred_fft, target_fft)

class L1Loss(nn.Module):
    """L1 (mean absolute error, MAE) loss.

    Args:
        loss_weight (float): Loss weight for L1 loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(L1Loss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * l1_loss(
            pred, target, weight, reduction=self.reduction)

class MSELoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MSELoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                             f'Supported ones are: {_reduction_modes}')

        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C, H, W). Predicted tensor.
            target (Tensor): of shape (N, C, H, W). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C, H, W). Element-wise
                weights. Default: None.
        """
        return self.loss_weight * mse_loss(
            pred, target, weight, reduction=self.reduction)

class PSNRLoss(nn.Module):

    def __init__(self, loss_weight=1.0, reduction='mean', toY=False):
        super(PSNRLoss, self).__init__()
        assert reduction == 'mean'
        self.loss_weight = loss_weight
        self.scale = 10 / np.log(10)
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def forward(self, pred, target):
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.

            pred, target = pred / 255., target / 255.
            pass
        assert len(pred.size()) == 4

        return self.loss_weight * self.scale * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()

#
# class CrossEntropyLoss(nn.Module):
#     def __init__(self, loss_weight=1.0, reduction='mean'):
#         super().__init__()
#         self.loss_weight = loss_weight
#         # CrossEntropyLoss 在内部对 Logits 进行 LogSoftmax
#         self.criterion = nn.CrossEntropyLoss(reduction=reduction)
#
#     def forward(self, pred, target):
#         # pred: (B, C, H, W) Logits, target: (B, H, W) Class IDs
#         # Permute pred to (B, C, H, W) -> (B, C, H*W) -> (B, H*W, C)
#         # However, nn.CrossEntropyLoss expects (N, C, ...) and target (N, ...)
#
#         # We need target to be long-tensor of class indices (B, H, W)
#         # CrossEntropyLoss expects target to be (B, H, W) with dtype torch.long
#
#         # We need to reshape pred from (B, C, H, W) to (B*H*W, C) for standard classification loss if needed,
#         # but nn.CrossEntropyLoss supports (N, C, H, W) input since PyTorch 1.10.
#
#         # Assuming your target is (B, H, W) LongTensor:
#         return self.loss_weight * self.criterion(pred, target.long())


class PhysicsGuidedPhaseLoss(nn.Module):
    """
    物理引导的绝对相位损失 (PGAP Loss)
    核心思想：
    不直接监督 sin, cos, k，而是监督由它们合成的绝对相位 Phi。
    公式：Phi = 2 * pi * k + atan2(sin, cos)
    这迫使网络在 k 的跳变点和相位的包裹点之间保持完美的同步。
    """

    def __init__(self, loss_weight=1.0, reduction='mean', smooth_weight=0.0):
        super(PhysicsGuidedPhaseLoss, self).__init__()
        self.loss_weight = loss_weight
        self.smooth_weight = smooth_weight  # 可选：由梯度损失控制平滑度
        self.criterion = torch.nn.L1Loss(reduction=reduction)

    def forward(self, pred, target):
        # -----------------------------------------------------------
        # 输入形状假设：
        # pred: [B, 3, H, W] -> 通道顺序依次为 [sin, cos, k]
        # target: [B, 3, H, W] -> 通道顺序依次为 [sin_gt, cos_gt, k_gt]
        # -----------------------------------------------------------

        # 1. 拆分通道 (根据你的模型输出 return torch.cat([out_phase, out_order], dim=1))
        # out_phase 是 2 通道 (sin, cos)，out_order 是 1 通道 (k)
        pred_sin = pred[:, 0:1, :, :]
        pred_cos = pred[:, 1:2, :, :]
        pred_k = pred[:, 2:3, :, :]

        target_sin = target[:, 0:1, :, :]
        target_cos = target[:, 1:2, :, :]
        target_k = target[:, 2:3, :, :]

        # 2. 物理公式重建绝对相位 (Differentiable Reconstruction)
        # 利用 atan2 的可微性，将三个分量耦合在一起
        # torch.atan2 输出范围 (-pi, pi]
        pred_wrapped = torch.atan2(pred_sin, pred_cos)
        pred_abs_phase = 2 * torch.pi * pred_k + pred_wrapped

        # 对 Ground Truth 做同样的变换 (确保定义一致)
        # 如果你原本就有 GT 的绝对相位 Phi，也可以直接传进来
        with torch.no_grad():
            target_wrapped = torch.atan2(target_sin, target_cos)
            target_abs_phase = 2 * torch.pi * target_k + target_wrapped

        # 3. 计算绝对相位误差 (主要损失)
        loss_abs = self.criterion(pred_abs_phase, target_abs_phase)

        # 4. (可选) 梯度平滑约束
        # 绝对相位应该是空间连续的，或者是平滑变化的
        # 这能有效抑制 k 值预测错误导致的 2pi 尖峰噪声
        loss_grad = 0
        if self.smooth_weight > 0:
            loss_grad = self.gradient_loss(pred_abs_phase, target_abs_phase)

        return self.loss_weight * (loss_abs + self.smooth_weight * loss_grad)

    def gradient_loss(self, pred, target):
        # 计算 x 和 y 方向的梯度差异
        pred_dx = torch.abs(pred[:, :, :, :-1] - pred[:, :, :, 1:])
        target_dx = torch.abs(target[:, :, :, :-1] - target[:, :, :, 1:])

        pred_dy = torch.abs(pred[:, :, :-1, :] - pred[:, :, 1:, :])
        target_dy = torch.abs(target[:, :, :-1, :] - target[:, :, 1:, :])

        return torch.mean(torch.abs(pred_dx - target_dx)) + torch.mean(torch.abs(pred_dy - target_dy))



# class HPOCLoss(nn.Module):
#     def __init__(self, loss_weight=1.0, unit_weight=0, eps=1e-8):
#         super(HPOCLoss, self).__init__()
#         self.loss_weight = loss_weight
#         self.unit_weight = unit_weight
#         self.eps = eps
#
#     def forward(self, pred, target, **kwargs):
#         """
#         pred: 模型输出 [B, 3, H, W] -> (sin, cos, k)
#         target: 标签拼接 [B, 3, H, W] -> (gt_sin, gt_cos, gt_k)
#         """
#         # 分解通道
#         s_p, c_p, k_p = pred[:, 0:1, :, :], pred[:, 1:2, :, :], pred[:, 2:3, :, :]
#         s_g, c_g, k_g = target[:, 0:1, :, :], target[:, 1:2, :, :], target[:, 2:3, :, :]
#
#         # 1. 相位旋转度量 (Angular similarity)
#         # 利用复数点积: cos(theta_p - theta_g)
#         cos_diff = s_p * s_g + c_p * c_g
#         sin_diff = s_p * c_g - c_p * s_g
#         loss_angle = torch.mean(1.0 - cos_diff)
#
#         # 2. 耦合解缠误差 (Harmonic Consistency)
#         # 计算相对弧度误差并与级数 k 耦合
#         delta_theta = torch.atan2(sin_diff, cos_diff + self.eps)
#         # 物理约束：k 的跳变必须补偿包裹相位的缠绕
#         res_abs = (k_p - k_g) + (delta_theta / (2.0 * torch.pi))
#         loss_abs = torch.mean(res_abs ** 2)
#
#         # 3. 单位圆约束 (Geometry Constraint)
#         norm_sq = s_p ** 2 + c_p ** 2
#         loss_unit = torch.mean((norm_sq - 1.0) ** 2)
#
#         # 总损失权重化
#         # total_loss = loss_angle + loss_abs + self.unit_weight * loss_unit
#         total_loss = loss_abs
#         return self.loss_weight * total_loss
#
#
# class PCAPLoss(nn.Module):
#     """
#     Physically-Consistent Absolute Phase Loss for Structured Light.
#     专门针对 (Sin, Cos, K) 输出设计的物理一致性损失函数。
#     """
#
#     def __init__(self, loss_weight=1.0, eps=1e-6, grad_weight=2.0, circle_weight=1.0):
#         super(PCAPLoss, self).__init__()
#         self.loss_weight= loss_weight
#         self.eps = eps
#         self.grad_weight = grad_weight
#         self.circle_weight = circle_weight
#
#     def forward(self, pred, target):
#         """
#         pred: [B, 3, H, W] -> (pred_sin, pred_cos, pred_k)
#         target: [B, 3, H, W] -> (gt_sin, gt_cos, gt_k)
#         """
#         # 1. 拆分通道
#         p_sin, p_cos, p_k = pred[:, 0:1, :, :], pred[:, 1:2, :, :], pred[:, 2:3, :, :]
#         t_sin, t_cos, t_k = target[:, 0:1, :, :], target[:, 1:2, :, :], target[:, 2:3, :, :]
#
#         # -----------------------------------------------------------
#         # 2. 几何约束：单位圆损失 (Geometric Circle Loss)
#         # 强制 sin^2 + cos^2 = 1，保证相位向量的模长正确
#         # -----------------------------------------------------------
#         p_norm = torch.sqrt(p_sin ** 2 + p_cos ** 2 + self.eps)
#         loss_circle = F.mse_loss(p_norm, torch.ones_like(p_norm))
#
#         # -----------------------------------------------------------
#         # 3. 相位约束：角距离损失 (Angular Distance Loss)
#         # 利用 sin(θ1-θ2) = sinθ1cosθ2 - cosθ1sinθ2
#         # 我们最小化 1 - cos(θ1-θ2) = 1 - (p_cos*t_cos + p_sin*t_sin)
#         # -----------------------------------------------------------
#         inner_product = p_cos * t_cos + p_sin * t_sin
#         # 归一化点乘结果到 [-1, 1] 避免数值问题
#         loss_phase = torch.mean(1.0 - inner_product / (p_norm + self.eps))
#
#         # -----------------------------------------------------------
#         # 4. 阶数约束：绝对相位梯度一致性 (Gradient Consistency Loss)
#         # 核心：将 K 和 (sin, cos) 耦合起来。
#         # 定义绝对相位 Φ = wrap_phi + 2*pi*K
#         # 我们直接对 Φ 求空间梯度，并让预测的梯度与 GT 梯度一致。
#         # 这种方式能自动处理 K 在阶数跳变处的平滑性。
#         # -----------------------------------------------------------
#         def get_gradients(s, c, k):
#             # 使用微分求导公式避免 atan2 的不连续性：
#             # d(atan2(s,c)) = (c*ds - s*dc) / (s^2 + c^2)
#             # 这里简化处理：直接构造绝对相位图 (在 loss 计算中是可微的)
#             phi = torch.atan2(s, c + self.eps)
#             abs_phi = phi + 2 * 3.1415926535 * k
#
#             # 计算 H, W 方向梯度
#             grad_x = abs_phi[:, :, :, 1:] - abs_phi[:, :, :, :-1]
#             grad_y = abs_phi[:, :, 1:, :] - abs_phi[:, :, :-1, :]
#             return grad_x, grad_y
#
#         p_gx, p_gy = get_gradients(p_sin, p_cos, p_k)
#         t_gx, t_gy = get_gradients(t_sin, t_cos, t_k)
#
#         loss_grad = F.l1_loss(p_gx, t_gx) + F.l1_loss(p_gy, t_gy)
#
#         # -----------------------------------------------------------
#         # 5. 辅助阶数损失 (Order Regression)
#         # 基础的 K 阶 L1 损失
#         # -----------------------------------------------------------
#         loss_k = F.l1_loss(p_k, t_k)
#
#         # 总损失权重平衡
#         total_loss = self.loss_weight * (1.0 * loss_phase +
#                       0.5 * loss_k +
#                       self.circle_weight * loss_circle +
#                       self.grad_weight * loss_grad)
#
#         return total_loss
#
#
# class UnifiedPhaseLoss(nn.Module):
#     def __init__(self, loss_weight=1.0 ,grad_weight=2.0, harmonic_weight=1.5, unit_weight=0.5):
#         super().__init__()
#         self.loss_weight = loss_weight
#         self.grad_weight = grad_weight
#         self.harmonic_weight = harmonic_weight
#         self.unit_weight = unit_weight
#
#     def forward(self, pred, target):
#         # 通道拆分: [B, 3, H, W] -> (sin, cos, k)
#         s_p, c_p, k_p =  pred[:, 0:1, :, :], pred[:, 1:2, :, :], pred[:, 2:3, :, :]
#         s_g, c_g, k_g = target[:, 0:1, :, :], target[:, 1:2, :, :], target[:, 2:3, :, :]
#
#         # 1. 单位圆流形约束 (防止模型输出全 0 或无效值)
#         norm_sq = s_p ** 2 + c_p ** 2
#         loss_unit = F.mse_loss(norm_sq, torch.ones_like(norm_sq))
#
#         # 2. 调和一致性损失 (来自你的 HPOCLoss)
#         # 这是为了确保单个点的绝对相位数值精准
#         cos_diff = s_p * s_g + c_p * c_g
#         sin_diff = s_p * c_g - c_p * s_g
#         delta_theta = torch.atan2(sin_diff, cos_diff + 1e-8)
#         # 总绝对相位误差 (除以 2pi 归一化到 K 的量级)
#         loss_harmonic = torch.mean(((k_p - k_g) + delta_theta / (2.0 * torch.pi)) ** 2)
#
#         # 3. 空间梯度一致性损失 (降低 RMSE 的核心)
#         # 绝对相位 Φ_abs = atan2(s, c) + 2*pi*K
#         # 我们比较预测和 GT 的 Φ_abs 梯度，消除阶数边缘的跳变误差
#         def get_abs_phase(s, c, k):
#             return torch.atan2(s, c + 1e-8) + 2.0 * torch.pi * k
#
#         p_abs = get_abs_phase(s_p, c_p, k_p)
#         t_abs = get_abs_phase(s_g, c_g, k_g)
#
#         # 计算空间梯度 (H, W方向)
#         p_grad_x = p_abs[:, :, 1:] - p_abs[:, :, :-1]
#         p_grad_y = p_abs[:, 1:, :] - p_abs[:, :-1, :]
#         t_grad_x = t_abs[:, :, 1:] - t_abs[:, :, :-1]
#         t_grad_y = t_abs[:, 1:, :] - t_abs[:, :-1, :]
#
#         # 使用 L1 损失对梯度建模，对异常跳变（噪声）更鲁棒
#         loss_grad = F.l1_loss(p_grad_x, t_grad_x) + F.l1_loss(p_grad_y, t_grad_y)
#
#         # 4. 基础相位损失 (加速初期收敛)
#         loss_angle = torch.mean(1.0 - cos_diff)
#
#         # 总损失
#         return (loss_angle +
#                 self.harmonic_weight * loss_harmonic +
#                 self.grad_weight * loss_grad +
#                 0 * loss_unit)*self.loss_weight





class AbsPhaseLoss(torch.nn.Module):
    def __init__(self, w_abs=2.0, w_grad=0.5):
        super().__init__()

        self.w_abs = w_abs
        self.w_grad = w_grad

    def forward(self, pred, target):
        # 通道拆分: [B, 3, H, W] -> (sin, cos, k)
        s_p, c_p, k_p =  pred[:, 0:1, :, :], pred[:, 1:2, :, :], pred[:, 2:3, :, :]
        s_g, c_g, k_g = target[:, 0:1, :, :], target[:, 1:2, :, :], target[:, 2:3, :, :]


        # 1. 合成绝对相位
        # 使用 atan2 获取包裹相位 (-pi, pi)
        pred_wrapped = torch.atan2(s_p, c_p)
        gt_wrapped = torch.atan2(s_g,c_g)

        # 绝对相位计算: Phi = phi + 2 * pi * k
        pred_abs = pred_wrapped + 2 * torch.pi * k_p
        gt_abs = gt_wrapped + 2 * torch.pi * k_g

        # 2. 绝对相位总损失 (提升 RMSE 的核心)
        loss_abs = F.smooth_l1_loss(pred_abs, gt_abs)

        # 3. 梯度损失 (保持边缘平滑)
        def gradient(x):
            h_grad = x[:, :, 1:, :] - x[:, :, :-1, :]
            v_grad = x[:, :, :, 1:] - x[:, :, :, :-1]
            return h_grad, v_grad

        pred_gh, pred_gv = gradient(pred_abs)
        gt_gh, gt_gv = gradient(gt_abs)
        loss_grad = F.l1_loss(pred_gh, gt_gh) + F.l1_loss(pred_gv, gt_gv)

        total_loss = (self.w_abs * loss_abs +
                      self.w_grad * loss_grad)

        return total_loss
