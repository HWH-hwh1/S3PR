import argparse
import os
import math
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from basicsr.models.archs.UPRT_arch import UPRT
from einops import rearrange


def calc_phase(preds):
    img1 = preds[:, 0, :, :]
    img2 = preds[:, 1, :, :]

    phase = torch.atan2(-img1, -img2)
    return phase.unsqueeze(1)


def toTensor(img):
    img = torch.from_numpy(img)

    img = img.unsqueeze(0)
    return img.float()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str,
                        default='')
    parser.add_argument('--eval_file', type=str, default='')
    parser.add_argument('--outputs-dir', type=str, default='results_GAPR')
    args = parser.parse_args()
    sub_dirs = ['AbsolutePhase', 'Error', 'PredSin', 'PredCos']
    for sub in sub_dirs:
        path = os.path.join(args.outputs_dir, sub)
        if not os.path.exists(path):
            os.makedirs(path)

    cudnn.benchmark = True
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    torch.manual_seed(123)
    model = UPRT().to(device)
    test_state = torch.load(args.log_dir, map_location=device)
    model.load_state_dict(test_state['params'])
    model.eval()

    # datasets = ['FP1000']
    # fs = [48]
    datasets = ['FP672']
    fs = [100]

    for j in range(len(datasets)):
        MAEs = []
        RMSEs = []
        eval_dataset = os.path.join(args.eval_file, datasets[j])
        f = fs[j]


        for sub in sub_dirs:
            os.makedirs(os.path.join(args.outputs_dir, sub, datasets[j]), exist_ok=True)

        file_list = sorted([f for f in os.listdir(os.path.join(eval_dataset, 'iPattern')) if f.endswith('.npy')])

        for idx_iter in range(len(file_list)):

            base_filename = file_list[idx_iter].replace('.npy', '')


            inputs_data = np.load(os.path.join(eval_dataset, 'iPattern', file_list[idx_iter]))
            inputs = toTensor(inputs_data / 255.)


            label1_data = np.load(os.path.join(eval_dataset, 'PSin', file_list[idx_iter]))
            label1 = toTensor(label1_data / 127.5)

            label2_data = np.load(os.path.join(eval_dataset, 'PCos', file_list[idx_iter]))
            label2 = toTensor(label2_data / 127.5)

            order_data = np.load(os.path.join(eval_dataset, 'Fringe', file_list[idx_iter]))
            Order = toTensor(order_data)

            inputs = inputs.unsqueeze(0).to(device)
            labels = torch.cat([label1, label2], dim=0).unsqueeze(0).to(device)
            Order = Order.unsqueeze(0).to(device)


            GroundWrap = calc_phase(labels)
            maskl = torch.zeros(GroundWrap.shape).float().to(device)
            GroundWrap = torch.where(torch.abs(labels[:, 0, :, :]).unsqueeze(1) == 0, maskl.float(), GroundWrap)


            if datasets[j] == 'FP1000':
                GroundWrap = -GroundWrap + math.pi
            else:
                GroundWrap = GroundWrap + math.pi


            Phase = (GroundWrap + 2 * math.pi * Order) / f


            with torch.no_grad():
                preds = model(inputs)


            pred_sin_np = preds[0, 0, :, :].cpu().numpy()
            pred_cos_np = preds[0, 1, :, :].cpu().numpy()

            np.save(os.path.join(args.outputs_dir, 'PredSin', datasets[j], base_filename + '.npy'), pred_sin_np)
            np.save(os.path.join(args.outputs_dir, 'PredCos', datasets[j], base_filename + '.npy'), pred_cos_np)


            WrappedPhase = calc_phase(preds)
            WrappedPhase = torch.where(labels[:, 0, :, :].unsqueeze(1) == 0, maskl, WrappedPhase)

            if datasets[j] == 'FP1000':
                WrappedPhase = -WrappedPhase + math.pi
            else:
                WrappedPhase = WrappedPhase + math.pi

            # 解包裹
            Neworder = torch.round((f * Phase - WrappedPhase) / math.pi / 2)
            OrderGround = torch.round((f * Phase - GroundWrap) / math.pi / 2)

            NewPhase = (WrappedPhase + 2 * math.pi * Neworder.float()) / f
            Phase = (GroundWrap + 2 * math.pi * OrderGround.float()) / f
            Dif = Phase - NewPhase

            MAE = torch.mean(torch.abs(Dif)).cpu()
            RMSE = torch.sqrt(torch.mean((Dif) ** 2)).cpu()

            print('{}:{:.2f}/{:.2f} * 10^-4 rad'.format(base_filename, MAE * 10000, RMSE * 10000))


            AbsolutePhase = NewPhase.squeeze(0).squeeze(0).float().cpu().numpy()
            np.save(os.path.join(args.outputs_dir, 'AbsolutePhase', datasets[j], base_filename + '.npy'), AbsolutePhase)

            Error = Dif.squeeze(0).squeeze(0).float().cpu().numpy()
            np.save(os.path.join(args.outputs_dir, 'Error', datasets[j], base_filename + '.npy'), Error)

            MAEs.append(MAE)
            RMSEs.append(RMSE)

        print('Dataset: {} MAE: {:.2f} RMSE: {:.2f} * 10^-4 rad'.format(
            datasets[j], np.array(MAEs).mean() * 10000, np.array(RMSEs).mean() * 10000))