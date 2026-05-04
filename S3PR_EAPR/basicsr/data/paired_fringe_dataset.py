from torch.utils import data as data
from torchvision.transforms.functional import normalize

from basicsr.data.data_util import (paired_paths_from_folder,
                                    paired_paths_from_lmdb,
                                    paired_paths_from_meta_info_file)
from basicsr.data.transforms import augment, paired_random_crop_hw
from basicsr.utils import FileClient, imfrombytes, img2tensor, padding, mat2tensor

from basicsr.utils import scandir
import os
import math
import numpy as np
import scipy.io


class PairedFringeDataset(data.Dataset):

    def __init__(self, opt):
        super(PairedFringeDataset, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'

        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info_file' in self.opt and self.opt['meta_info_file'] is not None:
            self.paths = paired_paths_from_meta_info_file([self.lq_folder, self.gt_folder], ['lq', 'gt'],
                                                          self.opt['meta_info_file'], self.filename_tmpl)
        else:

            iPattern_dir = os.path.join(self.lq_folder, 'iPattern')

            self.paths = sorted(list(scandir(iPattern_dir, recursive=False, suffix=('.npy'))))
            if not self.paths:

                self.paths = sorted(list(scandir(iPattern_dir, recursive=False, suffix=('.mat'))))

            nums_gt = len(self.paths)
        self.nums = nums_gt

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        current_file_name = self.paths[index]


        try:
            gt_PSin_data = np.load(os.path.join(self.gt_folder, 'PSin', current_file_name))
            gt_PCos_data = np.load(os.path.join(self.gt_folder, 'PCos', current_file_name))

            order_data = np.load(os.path.join(self.gt_folder, 'Fringe', current_file_name))
            iPattern_data = np.load(os.path.join(self.lq_folder, 'iPattern', current_file_name))
        except ValueError:

            gt_PSin_data = scipy.io.loadmat(os.path.join(self.gt_folder, 'PSin', current_file_name))
            gt_PCos_data = scipy.io.loadmat(os.path.join(self.gt_folder, 'PCos', current_file_name))

            order_data = scipy.io.loadmat(os.path.join(self.gt_folder, 'Fringe', current_file_name))
            iPattern_data = scipy.io.loadmat(os.path.join(self.lq_folder, 'iPattern', current_file_name))

            gt_PSin_data = gt_PSin_data['PSin']
            gt_PCos_data = gt_PCos_data['PCos']
            order_data = order_data['Order']
            iPattern_data = iPattern_data['iPattern']


        gt_PSin = np.expand_dims(gt_PSin_data, axis=-1).astype(np.float32) / 127.5
        gt_PCos = np.expand_dims(gt_PCos_data, axis=-1).astype(np.float32) / 127.5

        order = np.expand_dims(order_data, axis=-1).astype(np.float32)



        img_lq = np.expand_dims(iPattern_data, axis=-1).astype(np.float32) / 255.



        img_gt = np.concatenate([gt_PSin, gt_PCos, order], axis=-1)


        if 'gt_size_h' in self.opt and 'gt_size_w' in self.opt:
            gt_size_h = int(self.opt['gt_size_h'])
            gt_size_w = int(self.opt['gt_size_w'])
            img_gt, img_lq = paired_random_crop_hw(img_gt, img_lq, gt_size_h, gt_size_w, 1,
                                                   'gt_path_L_and_R')

        # numpy to tensor
        img_gt, img_lq = mat2tensor([img_gt, img_lq], float32=True)

        # normalize
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)


        return {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': str(index),
            'gt_path': str(index)
        }

    def __len__(self):
        return self.nums


class PairedFringeDatasetTest(data.Dataset):


    def __init__(self, opt):
        super(PairedFringeDatasetTest, self).__init__()
        self.opt = opt
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None

        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'

        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info_file' in self.opt and self.opt['meta_info_file'] is not None:
            self.paths = paired_paths_from_meta_info_file([self.lq_folder, self.gt_folder], ['lq', 'gt'],
                                                          self.opt['meta_info_file'], self.filename_tmpl)
        else:

            iPattern_dir = os.path.join(self.lq_folder, 'iPattern')

            self.paths = sorted(list(scandir(iPattern_dir, recursive=False, suffix=('.npy'))))
            if not self.paths:

                self.paths = sorted(list(scandir(iPattern_dir, recursive=False, suffix=('.mat'))))

            nums_gt = len(self.paths)
        self.nums = nums_gt

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

        current_file_name = self.paths[index]


        try:
            gt_PSin_data = np.load(os.path.join(self.gt_folder, 'PSin', current_file_name))
            gt_PCos_data = np.load(os.path.join(self.gt_folder, 'PCos', current_file_name))
            order_data = np.load(os.path.join(self.gt_folder, 'Fringe', current_file_name))
            iPattern_data = np.load(os.path.join(self.lq_folder, 'iPattern', current_file_name))
        except ValueError:

            gt_PSin_data = scipy.io.loadmat(os.path.join(self.gt_folder, 'PSin', current_file_name))
            gt_PCos_data = scipy.io.loadmat(os.path.join(self.gt_folder, 'PCos', current_file_name))
            order_data = scipy.io.loadmat(os.path.join(self.gt_folder, 'Fringe', current_file_name))
            iPattern_data = scipy.io.loadmat(os.path.join(self.lq_folder, 'iPattern', current_file_name))

            gt_PSin_data = gt_PSin_data['PSin']
            gt_PCos_data = gt_PCos_data['PCos']
            order_data = order_data['Order']
            iPattern_data = iPattern_data['iPattern']




        gt_PSin = np.expand_dims(gt_PSin_data, axis=-1).astype(np.float32) / 127.5
        gt_PCos = np.expand_dims(gt_PCos_data, axis=-1).astype(np.float32) / 127.5


        order = np.expand_dims(order_data, axis=-1).astype(np.float32)

        img_lq = np.expand_dims(iPattern_data, axis=-1).astype(np.float32) / 255.


        img_gt = np.concatenate([gt_PSin, gt_PCos, order], axis=-1)

        if 'gt_size_h' in self.opt and 'gt_size_w' in self.opt:
            gt_size_h = int(self.opt['gt_size_h'])
            gt_size_w = int(self.opt['gt_size_w'])
            img_gt, img_lq = paired_random_crop_hw(img_gt, img_lq, gt_size_h, gt_size_w, 1,
                                                   'gt_path_L_and_R')

        # numpy to tensor
        img_gt, img_lq = mat2tensor([img_gt, img_lq], float32=True)

        # normalize
        if self.mean is not None or self.std is not None:
            normalize(img_lq, self.mean, self.std, inplace=True)
            normalize(img_gt, self.mean, self.std, inplace=True)
        return {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': str(index),
            'gt_path': str(index)
        }

    def __len__(self):
        return self.nums