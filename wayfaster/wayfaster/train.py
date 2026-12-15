import glob
import os
import torch
import argparse
import pytorch_lightning as pl
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, WeightedRandomSampler
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

# Custom packages
from train.dataloader import Dataset
from train.train_configs import get_cfg
from train.trainer import TrainingModule

def parse_config():
    # Get arguments
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify path config file')

    args = parser.parse_args()

    # Load default configs and merge with args
    config = get_cfg(args.cfg_file)

    return config

def main():
    configs = parse_config()

    print('configs:\n', configs)

    pl.seed_everything(configs.SEED, workers=True)

    # Image transform
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor()])

    train_dataset = Dataset(configs, configs.DATASET.TRAIN_DATA, transform=transform, train=True)
    valid_dataset = Dataset(configs, configs.DATASET.VALID_DATA)

    train_loader = DataLoader(
        train_dataset,
        batch_size  = configs.TRAINING.BATCHSIZE,
        num_workers = configs.TRAINING.WORKERS,
        sampler     = WeightedRandomSampler(train_dataset.sample_weights(), len(train_dataset)),
        drop_last   = True,
        pin_memory  = True
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size  = configs.TRAINING.BATCHSIZE,
        shuffle     = False,
        num_workers = configs.TRAINING.WORKERS,
        drop_last   = True,
        pin_memory  = True
    )

    model = TrainingModule(configs)

    # Load a previously trained network
    if configs.MODEL.LOAD_NETWORK is not None:
        print('Loading saved network from {}'.format(configs.MODEL.LOAD_NETWORK))
        # shortcut: weights_only rejects full Lightning .ckpt (EasyDict hparams); use a tensor-only file like pretrained/wayfaster_weights_only.pt
        pretrained_dict = torch.load(configs.MODEL.LOAD_NETWORK, map_location='cpu', weights_only=True)['state_dict']
        # Load only the network: TrainingModule.gamma depends on TRAINING.HORIZON/GAMMA of this run, not of pretraining.
        # The old (mu, nu) output layer travmap_head.3 has no counterpart; speed_mlp, cost_head and fourier_b are new.
        own = model.model.state_dict()
        loaded = {k.removeprefix('model.'): v for k, v in pretrained_dict.items()
                  if k.removeprefix('model.') in own and own[k.removeprefix('model.')].shape == v.shape}
        missing, _ = model.model.load_state_dict(loaded, strict=False)
        assert all(k.split('.')[0] in ('speed_mlp', 'cost_head', 'fourier_b') for k in missing), missing
        print(f'Loaded {len(loaded)} tensors; new (not loaded): {missing}')

    # Initialize logger
    wandb_logger = WandbLogger(
        project="WayFASTER",
        log_model="all",
    )

    # Two checkpoints per run (one folder per run, so runs never mix): the best epoch by valid_trav_loss
    # (the cost head's own error; valid_loss is dominated by the depth term and picked the wrong epoch),
    # and the latest epoch, overwritten every epoch. No save_last: Lightning only rewrites last.ckpt
    # when a new best is saved, so it silently froze at the best epoch. The latest one is a full checkpoint
    # (optimizer, epoch, callback state) so an interrupted run can resume from it.
    checkpoint_callback = ModelCheckpoint(
        dirpath             = f'checkpoints/{configs.TAG}',
        filename            = 'checkpoint_{epoch}-{valid_trav_loss:.4f}',
        monitor             = "valid_trav_loss",
        save_weights_only   = True,
        save_top_k          = 1)
    latest_callback = ModelCheckpoint(
        dirpath             = f'checkpoints/{configs.TAG}',
        filename            = 'last-{epoch}',
        monitor             = None,
        save_weights_only   = False,
        save_top_k          = 1)

    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    trainer = pl.Trainer(
        devices=1,
        num_nodes=1,
        gradient_clip_val=10,
        sync_batchnorm=False,
        enable_model_summary=True,
        accelerator='gpu',
        logger=wandb_logger,
        default_root_dir=f'checkpoints/{configs.TAG}',
        max_epochs=configs.TRAINING.EPOCHS,
        precision=configs.TRAINING.PRECISION,
        strategy='auto',
        callbacks=[checkpoint_callback, latest_callback, lr_monitor],
    )

    # Resume an interrupted run (e.g. a power cut) of this TAG from its newest last-{epoch}.ckpt.
    # A new run needs a new TAG, or a finished run "resumes" at max_epochs and does nothing.
    last = sorted(glob.glob(f'checkpoints/{configs.TAG}/last-*.ckpt'), key=os.path.getmtime)
    if last:
        print(f'Resuming from {last[-1]}')
    # weights_only=False: our own checkpoint holds the EasyDict config, which torch's safe loader refuses.
    trainer.fit(model, train_loader, valid_loader, ckpt_path=last[-1] if last else None, weights_only=False)

if __name__ == "__main__":
    main()
