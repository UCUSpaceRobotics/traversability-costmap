#!/usr/bin/env python3
"""HISTORICAL: needs the code as of commit fa6748c (git worktree add ../e8 fa6748c). Later commits removed
Dataset(weights=...) and made TrainingModule build the vibration-cost head, so this crashes on current code.
Short timing test for the E8 fine-tune: 20 train + 10 val batches, offline wandb into a throw-away dir, no checkpoints.
Run from wayfaster/:  python ../results/train_e8/timing_test.py configs/finetune_rover.yaml <throwaway_wandb_dir>"""
import sys
import time

sys.path.insert(0, 'wayfaster')
import pytorch_lightning as pl  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms as transforms  # noqa: E402
from pytorch_lightning.loggers import WandbLogger  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402  (train/ package shadows train.py)
from train.trainer import TrainingModule  # noqa: E402


class Clock(pl.Callback):
    def __init__(self):
        self.t = {'train': [], 'val': []}

    def on_train_batch_end(self, *a):
        self.t['train'].append(time.time())

    def on_validation_batch_end(self, *a):
        self.t['val'].append(time.time())


def per_batch(ts):
    return (ts[-1] - ts[3]) / (len(ts) - 4)  # skip warm-up batches


c = get_cfg(sys.argv[1])
t0 = time.time()
tr = Dataset(c, c.DATASET.TRAIN_DATA, transform=transforms.Compose([transforms.ToPILImage(), transforms.ColorJitter(.2, .2, .2, .1), transforms.ToTensor()]), train=True)
va = Dataset(c, c.DATASET.VALID_DATA, weights=tr.weights)
t_data = time.time() - t0
kw = dict(batch_size=c.TRAINING.BATCHSIZE, num_workers=c.TRAINING.WORKERS, drop_last=True, pin_memory=True)
tl, vl = DataLoader(tr, shuffle=True, **kw), DataLoader(va, shuffle=False, **kw)
m = TrainingModule(c)
sd = torch.load(c.MODEL.LOAD_NETWORK, map_location='cpu', weights_only=True)['state_dict']
m.model.load_state_dict({k.removeprefix('model.'): v for k, v in sd.items() if k.startswith('model.')})
clock = Clock()
pl.Trainer(accelerator='gpu', devices=1, precision=c.TRAINING.PRECISION, max_epochs=1, limit_train_batches=20,
           limit_val_batches=10, num_sanity_val_steps=0,
           logger=WandbLogger(project='WayFASTER', offline=True, save_dir=sys.argv[2], log_model=False), enable_checkpointing=False,
           gradient_clip_val=10, callbacks=[clock], enable_progress_bar=False).fit(m, tl, vl)
tb, vb = per_batch(clock.t['train']), per_batch(clock.t['val'])
epoch = len(tl) * tb + len(vl) * vb
print(f'dataset init {t_data:.0f} s | train {len(tr)} samples = {len(tl)} batches x {tb:.2f} s | '
      f'val {len(va)} samples = {len(vl)} batches x {vb:.2f} s | epoch ~{epoch / 60:.1f} min | '
      f'{c.TRAINING.EPOCHS} epochs ~{(t_data + c.TRAINING.EPOCHS * epoch) / 60:.0f} min | '
      f'GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
