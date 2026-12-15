"""Model inputs and output layout, without ROS: each function reproduces one step of training.

References (keep in sync when they change):
  RGB resize + intrinsics   wayfaster/wayfaster/train/dataloader.py, Dataset.__getitem__
  depth to millimetres      preprocessing/src/base.py, save_depth_png
  depth voxelization        preprocessing/src/make_npz.py, voxelize_mm (= the loader's read_pcloud)
  map layout                wayfaster/wayfaster/train/trainer.py, trav_criterion (grid_sample, align_corners=True)
"""
import struct

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

# sensor_msgs/Image encoding -> (channels, OpenCV conversion to RGB)
COLOR_ENCODINGS = {
    'rgb8': (3, None),
    'bgr8': (3, cv2.COLOR_BGR2RGB),
    'rgba8': (4, cv2.COLOR_RGBA2RGB),
    'bgra8': (4, cv2.COLOR_BGRA2RGB),
}


def _rows(msg, dtype, channels=1):
    """Image message data as (height, width[, channels]) without the row padding."""
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    data = data[:, :msg.width * channels * np.dtype(dtype).itemsize].view(dtype)
    return data.reshape(msg.height, msg.width, channels) if channels > 1 else data


def rgb_from_msg(msg):
    """sensor_msgs/Image -> (H, W, 3) uint8 RGB. Training decoded JPEG to BGR, then converted to RGB."""
    if msg.encoding not in COLOR_ENCODINGS:
        raise ValueError(f'Unsupported RGB encoding {msg.encoding!r}; expected one of {list(COLOR_ENCODINGS)}')
    channels, code = COLOR_ENCODINGS[msg.encoding]
    image = _rows(msg, np.uint8, channels)
    return cv2.cvtColor(image, code) if code is not None else image.copy()


def mm_from_metres(metres):
    """Depth in metres -> uint16 millimetres, 0 = invalid, as save_depth_png wrote for training."""
    mm = np.zeros(metres.shape, dtype=np.uint16)
    valid = np.isfinite(metres) & (metres > 0) & (metres <= 65.535)
    mm[valid] = np.rint(metres[valid] * 1000).astype(np.uint16)
    return mm


def rgb_from_compressed(msg):
    """sensor_msgs/CompressedImage (JPEG or PNG) -> (H, W, 3) uint8 RGB, as the converter decoded it (BGR, then RGB)."""
    bgr = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('RGB image could not be decoded')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def depth_mm_from_compressed(msg):
    """compressedDepth (16UC1 mm or quantized 32FC1) -> uint16 millimetres; same as preprocessing depth_from_compressed."""
    data = bytes(msg.data)
    offset = data.find(b'\x89PNG')
    if offset < 0:
        raise ValueError('compressedDepth message contains no PNG signature')
    image = cv2.imdecode(np.frombuffer(data[offset:], np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2:
        raise ValueError('Invalid single-channel compressedDepth PNG')
    raw = image.astype(np.float32)
    if '32FC1' in msg.format:
        if offset < 12:
            raise ValueError('Missing 12-byte depth quantization header')
        _, a, b = struct.unpack('<iff', data[:12])
        with np.errstate(divide='ignore', invalid='ignore'):
            metres = a / (raw - b)
        metres[raw == 0] = np.nan
    elif '16UC1' in msg.format:
        metres = raw / 1000.0
    else:
        raise ValueError(f'Unsupported compressed depth format: {msg.format!r}')
    return mm_from_metres(metres)


def depth_mm_from_msg(msg):
    """sensor_msgs/Image depth -> (H, W) uint16 millimetres, 0 = invalid, as save_depth_png wrote for training."""
    if msg.encoding == '32FC1':
        return mm_from_metres(_rows(msg, np.float32))
    if msg.encoding in ('16UC1', 'mono16'):
        return _rows(msg, np.uint16).copy()
    raise ValueError(f'Unsupported depth encoding {msg.encoding!r}; expected 32FC1 (m) or 16UC1 (mm)')


def prep_rgb(rgb, K, size):
    """RGB (H, W, 3) uint8 and its intrinsics -> model input (3, h, w) float32 in [0, 1] and scaled intrinsics.

    Same as the training loader: INTER_AREA resize and intrinsics rows scaled, only when both sides differ."""
    width, height = size
    K = np.array(K, dtype=np.float64)
    if width != rgb.shape[1] and height != rgb.shape[0]:
        K[:1] *= width / rgb.shape[1]
        K[1:2] *= height / rgb.shape[0]
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    if rgb.shape[:2] != (height, width):
        raise ValueError(f'Image {rgb.shape[1]}x{rgb.shape[0]} cannot become the model input {width}x{height}')
    return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, K


def camera_points(depth_mm, K, pixel_step=1):
    """Valid depth pixels as (3, N) float64 points in the optical camera frame (full-resolution depth, original K).

    Done once per frame; voxelize() then moves them with the frame's extrinsics, which change as the window slides."""
    height, width = depth_mm.shape
    vs, us = np.arange(0, height, pixel_step), np.arange(0, width, pixel_step)
    xx, yy = np.meshgrid(us, vs)
    depth = depth_mm[np.ix_(vs, us)].astype(np.float64) * 0.001
    good = depth > 0
    uvz = np.stack((xx[good] * depth[good], yy[good] * depth[good], depth[good]), 0)
    return np.linalg.inv(K) @ uvz


def voxelize(points, extrinsics, bounds):
    """Occupancy grids (T, Z, X, Y) float32 on the points' device, identical to voxelize_mm.

    points: T tensors (3, N) float64 from camera_points; extrinsics: (T, 4, 4) from the converter's pose code."""
    limits = [bounds[k] for k in ('xbound', 'ybound', 'zbound')]
    device = points[0].device
    dx = torch.tensor([b[2] for b in limits], dtype=torch.float64, device=device)[:, None]
    cx = torch.tensor(np.rint([b[1] / b[2] - 0.5 for b in limits]), dtype=torch.float64, device=device)[:, None]
    nx = [int(round((b[1] - b[0]) / b[2])) for b in limits]
    size = torch.tensor(nx, device=device)[:, None]
    grid = torch.zeros((len(points), nx[2], nx[0], nx[1]), dtype=torch.float32, device=device)
    for t, (cam, extr) in enumerate(zip(points, extrinsics)):
        extr = torch.as_tensor(np.asarray(extr), dtype=torch.float64, device=device)
        pts = extr[:3, :3] @ cam + extr[:3, 3:]
        idx = torch.round(cx - pts / dx - 0.5).long()
        idx = idx[:, ((idx >= 0) & (idx < size)).all(0)]
        grid[t, idx[2], idx[0], idx[1]] = 1.0
    return grid


def transform_matrix(transform):
    """geometry_msgs/Transform -> 4x4 ^parent T_child (as base.tf_to_matrix)."""
    t, q = transform.translation, transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


def occupancy_layout(bounds):
    """OccupancyGrid (resolution, width, height, origin x, origin y) in base_footprint.

    Training reads the map with grid_sample(align_corners=True) between the bounds, so the first and last cell
    centres sit exactly on them: cell size = (max - min) / (cells - 1), slightly above the 0.1 m voxel size."""
    (x0, x1, dx), (y0, y1, dy) = bounds['xbound'], bounds['ybound']
    nx, ny = int(round((x1 - x0) / dx)), int(round((y1 - y0) / dy))
    resolution = (x1 - x0) / (nx - 1)
    if not np.isclose(resolution, (y1 - y0) / (ny - 1)):
        raise ValueError('OccupancyGrid needs the same cell size in x and y; check GRID_BOUNDS')
    return resolution, nx, ny, x0 - resolution / 2, y0 - resolution / 2


def observed_mask(bounds, K, size, cam2base):
    """(X, Y) bool in model indexing: ground cells (z = 0 in base_footprint) the newest camera image can see.

    A cell is seen when its centre lands inside the image (intrinsics K of the model input, size (width, height))
    at a depth within dbound, the range the model builds its image features over. Occlusion is not considered."""
    (x0, x1, dx), (y0, y1, dy) = bounds['xbound'], bounds['ybound']
    nx, ny = int(round((x1 - x0) / dx)), int(round((y1 - y0) / dy))
    x = x1 - np.arange(nx) * (x1 - x0) / (nx - 1)          # model row 0 is the far end of x, column 0 of y
    y = y1 - np.arange(ny) * (y1 - y0) / (ny - 1)
    ground = np.zeros((nx, ny, 3))
    ground[..., 0], ground[..., 1] = x[:, None], y[None, :]
    base2cam = np.linalg.inv(cam2base)
    cam = ground @ base2cam[:3, :3].T + base2cam[:3, 3]
    depth = cam[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = K[0, 0] * cam[..., 0] / depth + K[0, 2]
        v = K[1, 1] * cam[..., 1] / depth + K[1, 2]
    return ((depth >= bounds['dbound'][0]) & (depth <= bounds['dbound'][1])
            & (u >= 0) & (u < size[0]) & (v >= 0) & (v < size[1]))


def to_occupancy(cost, observed=None):
    """Model map (X, Y) in [0, 1] -> OccupancyGrid data, 0 = smooth .. 100 = rough, -1 = not observed.

    Model row 0 is the far end of x (ahead) and column 0 the far end of y (left); OccupancyGrid wants
    rows along +y and columns along +x."""
    data = np.clip(np.rint(cost * 100), 0, 100)
    if observed is not None:
        data = np.where(observed, data, -1)
    return data[::-1, ::-1].T.astype(np.int8).ravel()


def choose_speed(measured, last, stop_speed, min_speed, max_speed):
    """Speed for the vibration head: |measured|, or the last driving speed while (nearly) stopped
    (labels exist only above min_speed_mps), clamped to the speeds the training recordings cover."""
    speed = abs(measured) if abs(measured) > stop_speed else last
    return min(max(speed, min_speed), max_speed)
