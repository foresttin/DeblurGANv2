import csv
import logging
import os
import random
import time
from functools import partial

import cv2
import numpy as np
import torch
import torch.optim as optim
import tqdm
import yaml
from joblib import cpu_count
from torch.utils.data import DataLoader

from adversarial_trainer import GANFactory
from dataset import PairedDataset
from metric_counter import MetricCounter
from models.losses import get_loss
from models.models import get_model
from models.networks import convert_bn_to_per_sample, get_nets
from schedulers import LinearDecay, WarmRestart
from fire import Fire

cv2.setNumThreads(0)

# experiment branch: every new config key below is optional; when it is absent the original behavior is kept.
#   seed, num_workers, amp, output_dir, model.pretrained_weights, model.pretrained, model.bn_per_sample
#   adv_lambda == 0 -> discriminator is not built / trained (no_gan)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    # torch gives each worker a distinct seed (base_seed from the DataLoader generator + worker_id).
    # albumentations 2.x keeps its own RNG inside Compose, which forked workers would otherwise all copy,
    # so every worker would produce the same crop/flip sequence: reseed it per worker.
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)
    ds = torch.utils.data.get_worker_info().dataset
    pipeline = getattr(ds.transform_fn, 'pipeline', None)
    if pipeline is not None:
        pipeline.set_random_seed(s)


class Trainer:
    def __init__(self, config, train: DataLoader, val: DataLoader, max_iters=None):
        self.config = config
        self.train_dataset = train
        self.val_dataset = val
        self.adv_lambda = config['model']['adv_lambda']
        # adv_lambda == 0: the adversarial term vanishes, so skip building / training the discriminator
        self.no_gan = config['model']['d_name'] == 'no_gan' or self.adv_lambda == 0
        if self.no_gan:
            config['model']['d_name'] = 'no_gan'
        self.out_dir = config.get('output_dir', '.')
        os.makedirs(self.out_dir, exist_ok=True)
        self.metric_counter = MetricCounter(os.path.join(self.out_dir, config['experiment_desc']))
        self.warmup_epochs = config['warmup_num']
        self.amp = bool(config.get('amp', False))
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)
        self.max_iters = max_iters  # benchmark mode: stop after this many training iterations
        self.global_step = 0
        self.iter_log = None

    def _autocast(self):
        return torch.autocast('cuda', dtype=torch.float16, enabled=self.amp)

    def _ckpt_path(self, kind):
        return os.path.join(self.out_dir, '{}_{}.h5'.format(kind, self.config['experiment_desc']))

    def train(self):
        self._init_params()
        self._open_logs()
        for epoch in range(0, self.config['num_epochs']):
            if (epoch == self.warmup_epochs) and not (self.warmup_epochs == 0):
                self.netG.module.unfreeze()
                self.optimizer_G = self._get_optim(self.netG.parameters())
                self.scheduler_G = self._get_scheduler(self.optimizer_G)
            t0 = time.time()
            train_stats = self._run_epoch(epoch)
            if self.max_iters is not None:
                self._benchmark_report(train_stats)
                return
            t1 = time.time()
            val_stats = self._validate(epoch)
            lr = self.optimizer_G.param_groups[0]['lr']
            self.scheduler_G.step()
            self.scheduler_D.step()

            if self.metric_counter.update_best_model():
                torch.save({
                    'model': self.netG.state_dict()
                }, self._ckpt_path('best'))
            torch.save({
                'model': self.netG.state_dict()
            }, self._ckpt_path('last'))
            self._log_epoch(epoch, lr, train_stats, val_stats, t1 - t0, time.time() - t1)
            print(self.metric_counter.loss_message())
            logging.debug("Experiment Name: %s, Epoch: %d, Loss: %s" % (
                self.config['experiment_desc'], epoch, self.metric_counter.loss_message()))
        self._close_logs()

    def _run_epoch(self, epoch):
        self.metric_counter.clear()
        for param_group in self.optimizer_G.param_groups:
            lr = param_group['lr']

        epoch_size = self.config.get('train_batches_per_epoch') or len(self.train_dataset)
        if self.max_iters is not None:
            epoch_size = self.max_iters
        tq = tqdm.tqdm(self.train_dataset, total=epoch_size)
        tq.set_description('Epoch {}, lr {}'.format(epoch, lr))
        i = 0
        sums = dict(G=0.0, content=0.0, D=0.0, psnr=0.0, ssim=0.0, n=0)
        self.iter_times, self.data_times = [], []
        t_end = time.perf_counter()
        for data in tq:
            t_data = time.perf_counter()
            inputs, targets = self.model.get_input(data)
            with self._autocast():
                outputs = self.netG(inputs)
            loss_D = self._update_d(outputs, targets)
            self.optimizer_G.zero_grad()
            with self._autocast():
                loss_content = self.criterionG(outputs, targets)
                loss_adv = self.adv_trainer.loss_g(outputs, targets)
                loss_G = loss_content + self.adv_lambda * loss_adv
            self.scaler.scale(loss_G).backward()
            self.scaler.step(self.optimizer_G)
            self.scaler.update()
            self.metric_counter.add_losses(loss_G.item(), loss_content.item(), loss_D)
            curr_psnr, curr_ssim, img_for_vis = self.model.get_images_and_metrics(inputs, outputs, targets)
            self.metric_counter.add_metrics(curr_psnr, curr_ssim)
            tq.set_postfix(loss=self.metric_counter.loss_message())
            if not i:
                self.metric_counter.add_image(img_for_vis, tag='train')
            torch.cuda.synchronize()
            t_now = time.perf_counter()
            self.iter_times.append(t_now - t_end)
            self.data_times.append(t_data - t_end)
            t_end = t_now
            self._log_iter(epoch, lr, loss_G.item(), loss_content.item(), loss_D, curr_psnr, curr_ssim)
            for k, v in (('G', loss_G.item()), ('content', loss_content.item()), ('D', loss_D),
                         ('psnr', curr_psnr), ('ssim', curr_ssim)):
                sums[k] += float(v)
            sums['n'] += 1
            i += 1
            if i >= epoch_size:  # original used `i > epoch_size`, which ran one extra batch
                break
        tq.close()
        if self.max_iters is None:
            self.metric_counter.write_to_tensorboard(epoch)
        return {k: (v / max(sums['n'], 1) if k != 'n' else v) for k, v in sums.items()}

    def _validate(self, epoch):
        self.metric_counter.clear()
        epoch_size = self.config.get('val_batches_per_epoch') or len(self.val_dataset)
        tq = tqdm.tqdm(self.val_dataset, total=epoch_size)
        tq.set_description('Validation')
        i = 0
        sums = dict(G=0.0, content=0.0, psnr=0.0, ssim=0.0, n=0)
        for data in tq:
            inputs, targets = self.model.get_input(data)
            with torch.no_grad(), self._autocast():
                outputs = self.netG(inputs)
                loss_content = self.criterionG(outputs, targets)
                loss_adv = self.adv_trainer.loss_g(outputs, targets)
            loss_G = loss_content + self.adv_lambda * loss_adv
            self.metric_counter.add_losses(loss_G.item(), loss_content.item())
            curr_psnr, curr_ssim, img_for_vis = self.model.get_images_and_metrics(inputs, outputs, targets)
            self.metric_counter.add_metrics(curr_psnr, curr_ssim)
            for k, v in (('G', loss_G.item()), ('content', loss_content.item()), ('psnr', curr_psnr),
                         ('ssim', curr_ssim)):
                sums[k] += float(v)
            sums['n'] += 1
            if not i:
                self.metric_counter.add_image(img_for_vis, tag='val')
            i += 1
            if i >= epoch_size:
                break
        tq.close()
        self.metric_counter.write_to_tensorboard(epoch, validation=True)
        return {k: (v / max(sums['n'], 1) if k != 'n' else v) for k, v in sums.items()}

    def _update_d(self, outputs, targets):
        if self.no_gan:
            return 0
        self.optimizer_D.zero_grad()
        with self._autocast():
            loss_D = self.adv_lambda * self.adv_trainer.loss_d(outputs, targets)
        self.scaler.scale(loss_D).backward(retain_graph=True)
        self.scaler.step(self.optimizer_D)
        return loss_D.item()

    # ------------------------------------------------------------------ logging (experiment branch)
    def _open_logs(self):
        self.iter_log_f = open(os.path.join(self.out_dir, 'train_iter_log.csv'), 'w', newline='')
        self.iter_log = csv.writer(self.iter_log_f)
        self.iter_log.writerow(['epoch', 'step', 'lr', 'loss_G', 'loss_content', 'loss_adv_weighted', 'loss_D',
                                'psnr_first_img', 'ssim_first_img', 'iter_s', 'data_wait_s'])
        self.epoch_log_f = open(os.path.join(self.out_dir, 'train_epoch_log.csv'), 'w', newline='')
        self.epoch_log = csv.writer(self.epoch_log_f)
        self.epoch_log.writerow(['epoch', 'lr', 'train_loss_G', 'train_loss_content', 'train_loss_adv_weighted',
                                 'train_loss_D', 'train_psnr', 'train_ssim', 'val_loss_G', 'val_loss_content',
                                 'val_loss_adv_weighted', 'val_psnr', 'val_ssim', 'train_s', 'val_s'])

    def _log_iter(self, epoch, lr, lg, lc, ld, psnr, ssim):
        self.global_step += 1
        if self.iter_log is None:
            return
        self.iter_log.writerow([epoch, self.global_step, lr, f'{lg:.6f}', f'{lc:.6f}', f'{lg - lc:.6f}',
                                f'{float(ld):.6f}', f'{psnr:.4f}', f'{ssim:.4f}', f'{self.iter_times[-1]:.4f}',
                                f'{self.data_times[-1]:.4f}'])

    def _log_epoch(self, epoch, lr, tr, va, t_train, t_val):
        self.epoch_log.writerow([epoch, lr, f"{tr['G']:.6f}", f"{tr['content']:.6f}",
                                 f"{tr['G'] - tr['content']:.6f}", f"{tr['D']:.6f}", f"{tr['psnr']:.4f}",
                                 f"{tr['ssim']:.4f}", f"{va['G']:.6f}", f"{va['content']:.6f}",
                                 f"{va['G'] - va['content']:.6f}", f"{va['psnr']:.4f}", f"{va['ssim']:.4f}",
                                 f'{t_train:.1f}', f'{t_val:.1f}'])
        self.iter_log_f.flush()
        self.epoch_log_f.flush()

    def _close_logs(self):
        self.iter_log_f.close()
        self.epoch_log_f.close()

    def _benchmark_report(self, train_stats):
        skip = min(10, len(self.iter_times) // 2)  # exclude warm-up iterations (cuDNN autotune, workers)
        it = np.array(self.iter_times[skip:])
        dw = np.array(self.data_times[skip:])
        t0 = time.time()
        self._validate(0)
        t_val = time.time() - t0
        n_train = len(self.train_dataset)
        msg = dict(iters_timed=len(it), s_per_iter_mean=round(float(it.mean()), 4),
                   s_per_iter_median=round(float(np.median(it)), 4),
                   data_wait_s_mean=round(float(dw.mean()), 4),
                   peak_vram_allocated_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   peak_vram_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
                   batch_size=self.train_dataset.batch_size, iters_per_epoch=n_train,
                   val_pass_s=round(t_val, 1), amp=self.amp, no_gan=self.no_gan, adv_lambda=self.adv_lambda,
                   disc_loss=self.config['model']['disc_loss'], d_name=self.config['model']['d_name'],
                   loss_G_mean=round(train_stats['G'], 5), loss_content_mean=round(train_stats['content'], 5),
                   loss_D_mean=round(train_stats['D'], 5))
        for e in (20, 25, 30):
            msg[f'est_min_{e}ep'] = round(e * (n_train * float(it.mean()) + t_val) / 60, 1)
        print('BENCHMARK', msg)
        with open(os.path.join(self.out_dir, 'benchmark.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(msg.keys()))
            w.writeheader()
            w.writerow(msg)
        self._close_logs()

    def _get_optim(self, params):
        if self.config['optimizer']['name'] == 'adam':
            optimizer = optim.Adam(params, lr=self.config['optimizer']['lr'])
        elif self.config['optimizer']['name'] == 'sgd':
            optimizer = optim.SGD(params, lr=self.config['optimizer']['lr'])
        elif self.config['optimizer']['name'] == 'adadelta':
            optimizer = optim.Adadelta(params, lr=self.config['optimizer']['lr'])
        else:
            raise ValueError("Optimizer [%s] not recognized." % self.config['optimizer']['name'])
        return optimizer

    def _get_scheduler(self, optimizer):
        if self.config['scheduler']['name'] == 'plateau':
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                             mode='min',
                                                             patience=self.config['scheduler']['patience'],
                                                             factor=self.config['scheduler']['factor'],
                                                             min_lr=self.config['scheduler']['min_lr'])
        elif self.config['optimizer']['name'] == 'sgdr':
            scheduler = WarmRestart(optimizer)
        elif self.config['scheduler']['name'] == 'linear':
            scheduler = LinearDecay(optimizer,
                                    min_lr=self.config['scheduler']['min_lr'],
                                    num_epochs=self.config['num_epochs'],
                                    start_epoch=self.config['scheduler']['start_epoch'])
        else:
            raise ValueError("Scheduler [%s] not recognized." % self.config['scheduler']['name'])
        return scheduler

    @staticmethod
    def _get_adversarial_trainer(d_name, net_d, criterion_d):
        if d_name == 'no_gan':
            return GANFactory.create_model('NoGAN')
        elif d_name == 'patch_gan' or d_name == 'multi_scale':
            return GANFactory.create_model('SingleGAN', net_d, criterion_d)
        elif d_name == 'double_gan':
            return GANFactory.create_model('DoubleGAN', net_d, criterion_d)
        else:
            raise ValueError("Discriminator Network [%s] not recognized." % d_name)

    def _init_params(self):
        self.criterionG, criterionD = get_loss(self.config['model'])
        self.netG, netD = get_nets(self.config['model'])
        weights = self.config['model'].get('pretrained_weights')
        if weights:  # fine-tuning: start from a full generator checkpoint ({'model': state_dict})
            missing, unexpected = self.netG.load_state_dict(torch.load(weights, map_location='cpu')['model'])
            print(f'loaded generator weights from {weights}')
        if self.config['model'].get('bn_per_sample'):
            # batch_size > 1 but BatchNorm statistics per image, as in batch_size-1 training and in predict.py
            n_bn = convert_bn_to_per_sample(self.netG)
            print(f'bn_per_sample: {n_bn} BatchNorm2d layers normalize each sample with its own statistics')
        if self.warmup_epochs == 0:
            # original: the FPN backbone is frozen in __init__ and only unfrozen at epoch == warmup_num (> 0),
            # so warmup_num: 0 kept it frozen forever. 0 now means "train everything from the start".
            self.netG.module.unfreeze()
        self.netG.cuda()
        self.adv_trainer = self._get_adversarial_trainer(self.config['model']['d_name'], netD, criterionD)
        self.model = get_model(self.config['model'])
        self.optimizer_G = self._get_optim(filter(lambda p: p.requires_grad, self.netG.parameters()))
        self.optimizer_D = self._get_optim(self.adv_trainer.get_params())
        self.scheduler_G = self._get_scheduler(self.optimizer_G)
        self.scheduler_D = self._get_scheduler(self.optimizer_D)
        n_tr = sum(p.numel() for p in self.netG.parameters() if p.requires_grad)
        print(f'generator trainable params: {n_tr / 1e6:.2f}M | discriminator: '
              f"{'none (no_gan)' if self.no_gan else self.config['model']['d_name']}")


def main(config_path='config/config.yaml', max_iters=None, output_dir=None):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)
    if output_dir:
        config['output_dir'] = output_dir
    seed = config.get('seed')
    if seed is not None:
        set_seed(seed)
    if config.get('output_dir'):
        os.makedirs(config['output_dir'], exist_ok=True)
        with open(os.path.join(config['output_dir'], 'config_used.yaml'), 'w') as f:
            yaml.safe_dump(config, f, sort_keys=False)

    batch_size = config.pop('batch_size')
    num_workers = config.get('num_workers', 0)
    # get_dataloader = partial(DataLoader,
    #                          batch_size=batch_size,
    #                          num_workers=0 if os.environ.get('DEBUG') else cpu_count(),
    #                          shuffle=True, drop_last=True)

    def make_loader(dataset, train):
        g = None
        if seed is not None:  # dedicated generator: data order does not depend on other RNG use (e.g. D init)
            g = torch.Generator()
            g.manual_seed(seed + (0 if train else 1))
        # val: fixed order, keep the last partial batch (original: shuffle=True, drop_last=True for both)
        shuffle = train or seed is None
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=train or seed is None,
                          num_workers=num_workers, worker_init_fn=worker_init_fn if num_workers else None,
                          generator=g, persistent_workers=False, pin_memory=bool(num_workers))

    train_cfg, val_cfg = config.pop('train'), config.pop('val')
    train = make_loader(PairedDataset.from_config(train_cfg), True)
    val = make_loader(PairedDataset.from_config(val_cfg), False)
    trainer = Trainer(config, train=train, val=val, max_iters=max_iters)
    trainer.train()


if __name__ == '__main__':
    Fire(main)
