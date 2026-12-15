#!/usr/bin/env python3
"""GPU step for the poster: costmaps of showcase frames 1329 (rocks 2-4 m ahead) and 119 (smooth ground, wheel
spot, depth stripes), computed exactly as results/showcase/showcase.py does, cached for the CPU figure scripts.

Run from wayfaster/ (one GPU job, ~1-2 min):  ../../.venv/bin/python ../results/poster/poster_maps.py
Writes results/poster/cache/frame_<n>.npz (not in git).
Models: old fine-tune (E8 epoch 5, 1 - safe speed: another label, so another scale), vibration cost (epoch 3),
calibrated camera (epoch 2), combined = max(calibrated, geometry within 3 m). Speed-conditioned maps at 0.5 m/s.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, 'wayfaster')
sys.path.insert(0, str(HERE.parent / 'train_vib'))
sys.path.insert(0, str(HERE.parents[1] / 'scripts'))
from compare_frame import load  # noqa: E402
from geometry_layer import cell_distance, combine, features, geometry_cost, height_map, sample_points  # noqa: E402
from train.dataloader import Dataset  # noqa: E402
from train.train_configs import get_cfg  # noqa: E402

FRAMES = (1329, 119)
SPEED = 0.5
MODELS = {  # name: (weights, config whose validation data the model was trained with)
    'old': ('checkpoints/finetune_rover_e8/checkpoint_epoch=5-valid_loss=0.1020.ckpt', 'configs/finetune_rover_vib.yaml'),
    'vib': ('checkpoints/finetune_rover_vib/wayfaster_vib_epoch3.pt', 'configs/finetune_rover_vib.yaml'),
    'cal': ('checkpoints/finetune_rover_vib_cal/checkpoint_epoch=2-valid_trav_loss=0.0151.ckpt', 'configs/finetune_rover_vib_cal.yaml'),
}


def main():
    (HERE / 'cache').mkdir(exist_ok=True)
    out = {raw: {} for raw in FRAMES}
    datasets = {}
    for name, (weights, cfg) in MODELS.items():
        c = get_cfg(cfg)
        if cfg not in datasets:
            datasets[cfg] = Dataset(c, c.DATASET.VALID_DATA)
        ds = datasets[cfg]
        sd = torch.load(weights, map_location='cpu', weights_only=weights.endswith('.pt'))['state_dict']
        vib = any('cost_head' in k for k in sd)
        net = load(weights, vib, c.MODEL)
        b = c.MODEL.GRID_BOUNDS
        for raw in FRAMES:
            idx = int(np.searchsorted(ds.keep, raw))
            assert ds.keep[idx] == raw, f'sample {raw} has no labelled path point'
            img, pc, K, E, states, label, w, dt, dm = [x.unsqueeze(0).cuda() for x in ds[idx]]
            with torch.no_grad():
                o = net(img, pc, K, E, dt)[0]
                m = (net.cost(o, SPEED, 0.) if vib else 1 - o[:, :1])[0, 0].cpu().numpy()
            o = out[raw]
            o[f'map_{name}'] = m
            if name != 'cal':
                continue
            # Calibrated data: camera image, path, label, geometry and combined map.
            st, lab = states[0].cpu().numpy(), label[0, :, 0].cpu().numpy()
            lab[w[0, :, 0].cpu().numpy() == 0] = np.nan
            on = np.isfinite(st[:, 0])
            st, lab = st[on], lab[on]
            bi = int(np.searchsorted(ds.bag_sizes, raw, side='right') - 1)
            rb, j = ds.rosbags[bi], raw - ds.bag_sizes[bi] + ds.n_frames - 1
            cam = np.linalg.inv(rb['cam2base'][j]) @ np.c_[st[:, :2], np.zeros(len(st)), np.ones(len(st))].T
            uv = rb['intrinsics'][j] @ cam[:3]
            h, _ = height_map(sample_points(ds, rb, raw - ds.bag_sizes[bi]), b, m.shape)
            geo = features(h)
            gcost = geometry_cost(geo[0], geo[1])
            o.update(rgb=cv2.cvtColor(cv2.imread(rb['color_image'][j]), cv2.COLOR_BGR2RGB), states=st, label=lab,
                     uv=uv[:2] / uv[2], in_front=cam[2] > .3, step=geo[0], slope=geo[1], rough=geo[2], geo_cost=gcost,
                     combined=combine(m, gcost, cell_distance(b, m.shape)),
                     extent=np.array([b['ybound'][1], b['ybound'][0], b['xbound'][0], b['xbound'][1]]))
        del net
        torch.cuda.empty_cache()
    for raw, o in out.items():
        np.savez_compressed(HERE / 'cache' / f'frame_{raw}.npz', **o)
        print('wrote', HERE / 'cache' / f'frame_{raw}.npz', sorted(o))


if __name__ == '__main__':
    main()
