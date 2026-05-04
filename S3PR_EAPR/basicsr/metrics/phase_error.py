import torch
import math




def calc_phase(preds):


    img1 = preds[:, 0:1, :, :]  # Sin
    img2 = preds[:, 1:2, :, :]  # Cos


    phase = torch.atan2(img1, -img2)

    return phase




def calculate_phase_rmse_direct(sr, gt, frequency):



    valid_mask = (gt[:, 0:1, :, :] != 0).squeeze(1)  # [B, H, W]

    if valid_mask.sum() == 0:
        return 0.0



    GroundWrap = calc_phase(gt)
    GroundWrap = GroundWrap + math.pi


    k_gt = gt[:, 2:3, :, :]

    Phi_GT = (GroundWrap + 2 * math.pi * k_gt) / frequency




    WrappedPhase = calc_phase(sr)

    WrappedPhase = WrappedPhase + math.pi


    k_pred_rounded = torch.round(sr[:, 2:3, :, :])


    Phi_Pred = (WrappedPhase + 2 * math.pi * k_pred_rounded) / frequency



    Dif = Phi_GT - Phi_Pred


    Dif_valid = Dif.squeeze(1)[valid_mask]  # [N_valid]

    rmse = torch.sqrt(torch.mean(Dif_valid ** 2))


    return rmse.item() * 10000




def calculate_phase_rmse_indirect(sr, gt, frequency):



    valid_mask = (gt[:, 0:1, :, :] != 0).squeeze(1)  # [B, H, W]

    if valid_mask.sum() == 0:
        return 0.0

    GroundWrap = calc_phase(gt)

    GroundWrap = GroundWrap + math.pi


    k_gt = gt[:, 2:3, :, :]

    Phi_GT = (GroundWrap + 2 * math.pi * k_gt) / frequency




    WrappedPhase = calc_phase(sr)

    WrappedPhase = WrappedPhase + math.pi


    Neworder = torch.round((frequency * Phi_GT - WrappedPhase) / (2 * math.pi))


    NewPhase = (WrappedPhase + 2 * math.pi * Neworder.float()) / frequency


    Dif = Phi_GT - NewPhase

    Dif_valid = Dif.squeeze(1)[valid_mask]


    rmse = torch.sqrt(torch.mean(Dif_valid ** 2))

    return rmse.item() * 10000




def calculate_k_accuracy(sr, gt):


    valid_mask = (gt[:, 0:1, :, :] != 0).squeeze(1)  # [B, H, W]

    if valid_mask.sum() == 0:
        return 0.0


    pred_k = sr[:, 2:3, :, :]
    gt_k = gt[:, 2:3, :, :]

    pred_k_round = torch.round(pred_k)
    gt_k_round = torch.round(gt_k)


    correct = (pred_k_round == gt_k_round).squeeze(1)  # [B, H, W]

    accuracy = correct[valid_mask].float().mean()

    return accuracy.item() * 100

def calculate_k_mae(sr, gt):


    valid_mask = (gt[:, 0:1, :, :] != 0).squeeze(1)  # [B, H, W]

    if valid_mask.sum() == 0:
        return 0.0


    pred_k = sr[:, 2:3, :, :]
    gt_k = gt[:, 2:3, :, :]

    diff = torch.abs(pred_k - gt_k).squeeze(1)  # [B, H, W]


    mae = diff[valid_mask].mean()

    return mae.item()




def calculate_SnRn_rmse(sr, gt):


    Dif = sr[:, :2, :, :] - gt[:, :2, :, :]


    return torch.sqrt(torch.mean(Dif ** 2)).item()

