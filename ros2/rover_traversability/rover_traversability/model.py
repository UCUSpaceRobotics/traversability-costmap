"""Load the WayFASTER checkpoint and run it on one window of frames.

The model code is not copied into this package: it is imported from the repository checkout (repo_root),
together with the converter's pose code, so live and training inputs cannot drift apart.
"""
import os
import pickle
import sys
import types
import warnings

import numpy as np
import torch
import yaml


class _Stub(dict):
    """Stands in for training-only classes in the checkpoint (e.g. the EasyDict config); never used here."""


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return _Stub


# Lets a Lightning checkpoint load without the training packages (easydict, ...) installed on the rover.
_PICKLE = types.SimpleNamespace(Unpickler=_Unpickler, load=pickle.load, __name__='pickle')


def add_repo_to_path(repo_root):
    """Make wayfaster/ (the model) and preprocessing/ (pose code, as `src`) importable."""
    for sub in ('wayfaster', 'preprocessing'):
        path = os.path.join(repo_root, sub)
        if not os.path.isdir(path):
            raise FileNotFoundError(f'{path} not found: set repo_root to the traversability-costmap checkout')
        if path not in sys.path:
            sys.path.insert(0, path)


def use_cpu_inverse_if_needed(device):
    """torch.inverse on the GPU needs cuSOLVER symbols that the Jetson CUDA 12.6.0 install lacks (PyTorch 2.9+
    for JetPack 6 fails with 'undefined symbol cusolverDnXsyevBatched_bufferSize'). The model inverts only
    a few 3x3 rotations per window, so on such a machine torch.inverse runs on the CPU. Elsewhere nothing changes."""
    try:
        torch.inverse(torch.eye(3, device=device))
        return False
    except RuntimeError:
        inverse = torch.inverse
        torch.inverse = lambda x: inverse(x.cpu()).to(x.device) if x.is_cuda else inverse(x)
        warnings.warn('GPU torch.inverse is unavailable (old cuSOLVER): inverting on the CPU')
        return True


class Model:
    """TravNet built from the config's MODEL section, weights from the checkpoint.

    The checkpoint decides the output: with cost_head weights it is the vibration model (one cost per cell
    at a chosen speed and turn rate), without them the original (mu, nu) model."""

    def __init__(self, checkpoint, config, device, precision='fp32'):
        if precision not in ('fp32', 'fp16'):
            raise ValueError(f"precision must be 'fp32' or 'fp16', got {precision!r}")
        if precision == 'fp16' and not device.startswith('cuda'):
            raise ValueError('precision fp16 needs a GPU (device: cuda)')
        self.precision = precision
        import torchvision
        from wayfaster.models import encoder_decoder
        from wayfaster.models.traversability_net import TravNet

        # The encoder calls resnet34(pretrained=True), which downloads ImageNet weights. The rover is
        # offline, and the checkpoint replaces every weight anyway.
        encoder_decoder.resnet34 = lambda **_: torchvision.models.resnet34(weights=None)

        with open(config) as handle:
            cfg = yaml.safe_load(handle)['MODEL']
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('device is cuda, but PyTorch sees no GPU: check the Jetson PyTorch install '
                               '(README.md) or set device: cpu')
        # weights_only=False: our own Lightning checkpoint stores its config (EasyDict), which the safe loader
        # refuses. Only load checkpoints you trained yourself.
        state = torch.load(checkpoint, map_location='cpu', weights_only=False, pickle_module=_PICKLE)
        state = state.get('state_dict', state)
        weights = {k.removeprefix('model.'): v for k, v in state.items() if k.startswith('model.')} or state
        self.vibration = any(k.startswith('cost_head.') for k in weights)

        # Only the vibration model needs the option; older code without it (e.g. main) builds the (mu, nu) model.
        extra = {'vibration_cost': True} if self.vibration else {}
        self.net = TravNet(cfg['GRID_BOUNDS'], cfg['INPUT_SIZE'], downsample=cfg['DOWNSAMPLE'],
                           image_dim=cfg['LATENT_DIM'], temporal_length=cfg['TIME_LENGTH'],
                           predict_depth=cfg['PREDICT_DEPTH'], fuse_pcloud=cfg['FUSE_PCLOUD'], **extra)
        self.net.load_state_dict(weights, strict=True)
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            use_cpu_inverse_if_needed(self.device)
        self.net.to(self.device).eval()
        self.bounds = cfg['GRID_BOUNDS']
        self.input_size = tuple(cfg['INPUT_SIZE'])   # (width, height)
        self.frames = int(cfg['TIME_LENGTH'])

    @torch.inference_mode()
    def predict(self, color, pcloud, intrinsics, extrinsics, speed, turn_rate):
        """One window -> [(label, (X, Y) cost in [0, 1], 0 = smooth)], the first entry for the cost map.

        color (T, 3, H, W), intrinsics (T, 3, 3), extrinsics (T, 4, 4): numpy; pcloud (T, Z, X, Y): tensor
        on the device. speed (m/s) and turn_rate (rad/s) are for the vibration model; the (mu, nu) model ignores them."""
        def batch(array):
            return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=self.device)[None]

        # fp16: mixed precision, the weights stay fp32 and the same checkpoint is used.
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.precision == 'fp16'):
            features = self.net(batch(color), pcloud[None], batch(intrinsics), batch(extrinsics))[0]
            if not self.vibration:
                mu, nu = features[0].float().cpu().numpy()
                return [('1 - mu (linear)', 1 - mu), ('1 - nu (angular)', 1 - nu)]
            return [(f'cost at {speed:.2f} m/s',
                     self.net.cost(features, speed, turn_rate)[0, 0].float().cpu().numpy())]
