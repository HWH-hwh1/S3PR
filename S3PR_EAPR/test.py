import argparse
import os
import math
import numpy as np
import torch
import torch.backends.cudnn as cudnn


from basicsr.models.archs.S3PR_EAPR import S3PR_EAPR


def calc_phase(preds):

    img1 = preds[:, 0, :, :]
    img2 = preds[:, 1, :, :]

    phase = torch.atan2(-img1, -img2)
    return phase.unsqueeze(1)


def toTensor(img):
    img = torch.from_numpy(img)
    # Adds channel dimension (C, H, W)
    img = img.unsqueeze(0)
    return img.float()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument('--log_dir', type=str,
                        default='')
    parser.add_argument('--eval_file', type=str, default='')
    parser.add_argument('--outputs-dir', type=str, default='results_EAPR')
    args = parser.parse_args()


    dir_abs_indirectk = os.path.join(args.outputs_dir, 'AbsolutePhase_Indirect_k')
    dir_err_indirectk = os.path.join(args.outputs_dir, 'Error_Indirect_k')

    dir_abs_predk = os.path.join(args.outputs_dir, 'AbsolutePhase_Pred_k')
    dir_err_predk = os.path.join(args.outputs_dir, 'Error_Pred_k')

    dir_order = os.path.join(args.outputs_dir, 'Predicted_Order')

    for d in [args.outputs_dir, dir_abs_indirectk, dir_err_indirectk, dir_abs_predk, dir_err_predk, dir_order]:
        if not os.path.exists(d):
            os.makedirs(d)


    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(123)

    model = S3PR_EAPR().to(device)



    test_state = torch.load(args.log_dir, map_location=device)
    if 'params' in test_state:
        model.load_state_dict(test_state['params'])
    else:
        model.load_state_dict(test_state)
    model.eval()

    datasets = ['FP1000']
    fs = [48]

    for j in range(len(datasets)):

        MAEs_1, RMSEs_1 = [], []

        MAEs_2, RMSEs_2 = [], []

        Order_Accuracies = []

        eval_dataset = os.path.join(args.eval_file, datasets[j])
        f = fs[j]

        for d in [dir_abs_indirectk, dir_err_indirectk, dir_abs_predk, dir_err_predk, dir_order]:
            os.makedirs(os.path.join(d, datasets[j]), exist_ok=True)

        file_list = sorted([f for f in os.listdir(os.path.join(eval_dataset, 'iPattern')) if f.endswith('.npy')])

        print(f"Start processing dataset: {datasets[j]}...")

        for idx_iter in range(len(file_list)):


            base_filename = file_list[idx_iter]

            # Input
            inputs_data = np.load(os.path.join(eval_dataset, 'iPattern', base_filename))
            inputs = toTensor(inputs_data / 255.)

            # Labels (Sin/Cos)
            label1_data = np.load(os.path.join(eval_dataset, 'PSin', base_filename))
            label1 = toTensor(label1_data / 127.5)
            label2_data = np.load(os.path.join(eval_dataset, 'PCos', base_filename))
            label2 = toTensor(label2_data / 127.5)

            # Ground Truth Order (k)
            order_data = np.load(os.path.join(eval_dataset, 'Fringe', base_filename))
            Order_GT = toTensor(order_data)

            # Move to device
            inputs = inputs.unsqueeze(0).to(device)
            labels = torch.cat([label1, label2], dim=0).unsqueeze(0).to(device)  # [B, 2, H, W]
            Order_GT = Order_GT.unsqueeze(0).to(device)  # [B, 1, H, W]


            GroundWrap = calc_phase(labels)
            maskl = torch.zeros(GroundWrap.shape).float().to(device)
            GroundWrap = torch.where(torch.abs(labels[:, 0, :, :]).unsqueeze(1) == 0, maskl, GroundWrap)


            if datasets[j] == 'FP1000':
                GroundWrap = -GroundWrap + math.pi
            else:
                GroundWrap = GroundWrap + math.pi


            Phase_Reference = (GroundWrap + 2 * math.pi * Order_GT) / f


            with torch.no_grad():
                preds = model(inputs)  # Output: [B, 3, H, W] -> (cos, sin, k)


            cos_pred = preds[:, 0:1, :, :]
            sin_pred = preds[:, 1:2, :, :]
            k_pred_raw = preds[:, 2:3, :, :]


            wrapped_input = torch.cat([cos_pred, sin_pred], dim=1)
            WrappedPhase_Pred = calc_phase(wrapped_input)


            WrappedPhase_Pred = torch.where(labels[:, 0, :, :].unsqueeze(1) == 0, maskl, WrappedPhase_Pred)


            if datasets[j] == 'FP1000':
                WrappedPhase_Pred = -WrappedPhase_Pred + math.pi
            else:
                WrappedPhase_Pred = WrappedPhase_Pred + math.pi



            k_Indirect = torch.round((f * Phase_Reference - WrappedPhase_Pred) / math.pi / 2)


            AbsPhase_Indirect_k = (WrappedPhase_Pred + 2 * math.pi * k_Indirect.float()) / f


            Dif1 = Phase_Reference - AbsPhase_Indirect_k
            MAE1 = torch.mean(torch.abs(Dif1)).cpu()
            RMSE1 = torch.sqrt(torch.mean((Dif1) ** 2)).cpu()


            k_pred_rounded = torch.round(k_pred_raw)

            AbsPhase_Pred_k = (WrappedPhase_Pred + 2 * math.pi * k_pred_rounded.float()) / f

            Dif2 = Phase_Reference - AbsPhase_Pred_k
            MAE2 = torch.mean(torch.abs(Dif2)).cpu()
            RMSE2 = torch.sqrt(torch.mean((Dif2) ** 2)).cpu()


            Order_Correct = torch.eq(Order_GT, k_pred_rounded.float()).float()
            Order_Accuracy = torch.mean(Order_Correct).cpu()

            name_no_ext = base_filename.replace('.npy', '')


            np.save(os.path.join(dir_abs_indirectk, datasets[j], name_no_ext + '.npy'),
                    AbsPhase_Indirect_k.squeeze().cpu().numpy())
            np.save(os.path.join(dir_err_indirectk, datasets[j], name_no_ext + '.npy'),
                    Dif1.squeeze().cpu().numpy())


            np.save(os.path.join(dir_abs_predk, datasets[j], name_no_ext + '.npy'),
                    AbsPhase_Pred_k.squeeze().cpu().numpy())
            np.save(os.path.join(dir_err_predk, datasets[j], name_no_ext + '.npy'),
                    Dif2.squeeze().cpu().numpy())

            np.save(os.path.join(dir_order, datasets[j], name_no_ext + '.npy'),
                    k_pred_rounded.squeeze().cpu().numpy())


            MAEs_1.append(MAE1)
            RMSEs_1.append(RMSE1)
            MAEs_2.append(MAE2)
            RMSEs_2.append(RMSE2)
            Order_Accuracies.append(Order_Accuracy)

            print(f'{name_no_ext}: '
                  f'Grp1(Indirect k) MAE/RMSE: {MAE1 * 10000:.2f}/{RMSE1 * 10000:.2f} | '
                  f'Grp2(Pd_k) MAE/RMSE: {MAE2 * 10000:.2f}/{RMSE2 * 10000:.2f} | '
                  f'Acc: {Order_Accuracy:.4f}')

        # Dataset Summary
        print('=' * 80)
        print(f'Dataset: {datasets[j]} Summary (* 10^-4 rad)')
        print(f'Group 1 (Using Indirect k) -> MAE: {np.mean(MAEs_1) * 10000:.2f}, RMSE: {np.mean(RMSEs_1) * 10000:.2f}')
        print(f'Group 2 (Using Pred k)     -> MAE: {np.mean(MAEs_2) * 10000:.2f}, RMSE: {np.mean(RMSEs_2) * 10000:.2f}')
        print(f'Order Accuracy             -> {np.mean(Order_Accuracies):.4f}')
        print('=' * 80)