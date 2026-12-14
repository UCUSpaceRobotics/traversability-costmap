"""Live inputs equal the training/converter inputs; no ROS or GPU needed.

    PYTHONPATH=ros2/rover_traversability python3 -m pytest ros2/rover_traversability/test
"""
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

torch = pytest.importorskip('torch')

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'preprocessing'))
from src.make_npz import voxelize_mm  # noqa: E402

from rover_traversability import geometry  # noqa: E402

BOUNDS = yaml.safe_load((REPO / 'wayfaster/configs/temporal_model.yaml').read_text())['MODEL']['GRID_BOUNDS']
K = np.array([[260.0, 0, 321.5], [0, 260.0, 181.2], [0, 0, 1]])


def camera_to_base(seed):
    """Optical frame (z forward, x right, y down) to base, a bit tilted, as on the rover."""
    rng = np.random.default_rng(seed)
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    tilt = Rotation.from_euler('zyx', rng.uniform(-0.2, 0.2, 3)).as_matrix()
    matrix = np.eye(4)
    matrix[:3, :3] = tilt @ optical
    matrix[:3, 3] = [0.3 + rng.uniform(-1, 1), rng.uniform(-1, 1), 0.6]
    return matrix


def image_msg(array, encoding, padding=0):
    """sensor_msgs/Image stand-in, rows padded like some drivers do."""
    rows = array.reshape(array.shape[0], -1).view(np.uint8)
    rows = np.hstack([rows, np.zeros((rows.shape[0], padding), np.uint8)])
    return SimpleNamespace(height=array.shape[0], width=array.shape[1], encoding=encoding,
                           step=rows.shape[1], data=rows.tobytes())


@pytest.mark.parametrize('step', [1, 2])
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_voxelize_equals_converter(seed, step):
    rng = np.random.default_rng(seed)
    depth = rng.integers(300, 9000, (360, 640)).astype(np.uint16)
    depth[rng.random(depth.shape) < 0.2] = 0
    extr = camera_to_base(seed)
    points = torch.from_numpy(geometry.camera_points(depth, K, step))
    live = geometry.voxelize([points], extr[None], BOUNDS)[0].numpy()
    expected = voxelize_mm(depth, K, extr, BOUNDS, step)
    assert live.shape == expected.shape and live.any()
    assert np.array_equal(live, expected)


def test_prep_rgb_equals_training_loader():
    rgb = np.random.default_rng(0).integers(0, 256, (360, 640, 3)).astype(np.uint8)
    color, K_small = geometry.prep_rgb(rgb, K, (320, 180))
    expected = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) / 255.0
    assert color.dtype == np.float32 and np.allclose(color, expected)
    assert np.allclose(K_small, np.diag([0.5, 0.5, 1]) @ K)


def test_color_messages():
    rgb = np.random.default_rng(0).integers(0, 256, (4, 5, 3)).astype(np.uint8)
    bgra = np.dstack([rgb[..., ::-1], np.full((4, 5), 255, np.uint8)])
    assert np.array_equal(geometry.rgb_from_msg(image_msg(np.ascontiguousarray(bgra), 'bgra8', padding=12)), rgb)
    assert np.array_equal(geometry.rgb_from_msg(image_msg(rgb, 'rgb8')), rgb)
    with pytest.raises(ValueError):
        geometry.rgb_from_msg(image_msg(rgb, 'yuv422'))


def test_compressed_messages_equal_training_decoders():
    pytest.importorskip('rosbags')   # preprocessing/src/base.py imports it
    from src.base import depth_from_compressed
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (24, 32, 3)).astype(np.uint8)
    jpeg = SimpleNamespace(data=cv2.imencode('.jpg', rgb[..., ::-1])[1].tobytes())
    bgr = cv2.imdecode(np.frombuffer(jpeg.data, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(geometry.rgb_from_compressed(jpeg), bgr[..., ::-1])
    raw = rng.integers(0, 4000, (24, 32)).astype(np.uint16)
    raw[0, :4] = 0
    png = cv2.imencode('.png', raw)[1].tobytes()
    quantized = struct.pack('<iff', 0, 80.0, 10.0) + b'\0' * 0 + png
    for format_, data in (('16UC1; compressedDepth png', png), ('32FC1; compressedDepth png', quantized)):
        msg = SimpleNamespace(format=format_, data=data)
        metres = depth_from_compressed(msg)
        expected = np.zeros(metres.shape, np.uint16)
        valid = np.isfinite(metres) & (metres > 0) & (metres <= 65.535)
        expected[valid] = np.rint(metres[valid] * 1000).astype(np.uint16)
        assert np.array_equal(geometry.depth_mm_from_compressed(msg), expected)


def test_depth_messages_as_saved_for_training():
    metres = np.array([[np.nan, 0.0, -1.0, 70.0, 1.2345, 2.0]], dtype=np.float32)
    mm = geometry.depth_mm_from_msg(image_msg(metres, '32FC1', padding=8))
    assert mm.dtype == np.uint16 and mm.tolist() == [[0, 0, 0, 0, int(np.rint(np.float32(1.2345) * 1000)), 2000]]
    raw = np.array([[0, 1500]], dtype=np.uint16)
    assert np.array_equal(geometry.depth_mm_from_msg(image_msg(raw, '16UC1')), raw)


def test_occupancy_cell_lands_where_training_reads_it():
    resolution, width, height, ox, oy = geometry.occupancy_layout(BOUNDS)
    (x0, x1, _), (y0, y1, _) = BOUNDS['xbound'], BOUNDS['ybound']
    # trainer.trav_criterion: point (x, y) reads model row (x1 - x)/(x1 - x0)*(X-1), column (y1 - y)/(y1 - y0)*(Y-1)
    x, y = 3.0, 1.5
    row, col = round((x1 - x) / (x1 - x0) * (width - 1)), round((y1 - y) / (y1 - y0) * (height - 1))
    cost = np.zeros((width, height))
    cost[row, col] = 1.0
    data = geometry.to_occupancy(cost).reshape(height, width)   # OccupancyGrid: data[r * width + c]
    (r,), (c,) = np.nonzero(data == 100)
    assert abs(ox + (c + 0.5) * resolution - x) <= resolution / 2 + 1e-9
    assert abs(oy + (r + 0.5) * resolution - y) <= resolution / 2 + 1e-9


def test_observed_mask_follows_the_camera_view():
    # Camera 0.5 m above the ground looking forward: optical z = base x, optical x = -base y, optical y = -base z.
    cam2base = np.eye(4)
    cam2base[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
    cam2base[2, 3] = 0.5
    K_small = np.array([[260.0, 0, 160], [0, 260.0, 90], [0, 0, 1]])
    mask = geometry.observed_mask(BOUNDS, K_small, (320, 180), cam2base)
    (x0, x1, _), (y0, y1, _) = BOUNDS['xbound'], BOUNDS['ybound']
    nx, ny = mask.shape

    def seen(x, y):   # model row (x1 - x)/(x1 - x0)*(X-1), column (y1 - y)/(y1 - y0)*(Y-1), as the loader reads it
        return mask[round((x1 - x) / (x1 - x0) * (nx - 1)), round((y1 - y) / (y1 - y0) * (ny - 1))]

    assert seen(3.0, 0.0) and seen(7.0, 0.5) and seen(3.0, -1.0)
    assert not seen(-1.0, 0.0)     # behind the camera
    assert not seen(0.5, 0.0)      # ground below the lower edge of the image
    assert not seen(3.0, 3.0) and not seen(3.0, -3.0)   # outside the field of view
    occupancy = geometry.to_occupancy(np.full((nx, ny), 0.5), mask).reshape(ny, nx)
    assert set(np.unique(occupancy)) == {-1, 50} and (occupancy == -1).sum() == (~mask).sum()


def test_choose_speed():
    args = dict(stop_speed=0.2, min_speed=0.3, max_speed=1.0)
    assert geometry.choose_speed(0.55, 0.5, **args) == 0.55
    assert geometry.choose_speed(-0.8, 0.5, **args) == 0.8      # reversing: magnitude
    assert geometry.choose_speed(0.05, 0.7, **args) == 0.7      # stopped: keep the last driving speed
    assert geometry.choose_speed(0.25, 0.7, **args) == 0.3      # slow: clamped to the trained range
    assert geometry.choose_speed(1.6, 0.7, **args) == 1.0
