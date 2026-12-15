"""Geometry layer (ROADMAP Change 2 steps b-c): height map from depth, then step height, slope, roughness per cell.

No learning. Cells are the model's BEV grid (10 cm); row 0 = farthest ahead (xmax), column 0 = leftmost (ymax).
NaN = no data (too few depth points), never "free".
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import maximum_filter, minimum_filter


def sample_points(ds, rb, j, pix=4, max_range=8.):
    """Depth points (N, 3) of a sample's frames j .. j+n_frames-1, in the base frame of its last frame
    (odometry-aligned via the dataloader's extrinsics)."""
    import cv2
    frames = range(j, j + ds.n_frames)
    ext = ds.get_extrinsics(rb, [rb['image_timestamp'][f] for f in frames], [rb['cam2base'][f].copy() for f in frames])
    pts = []
    for f, E in zip(frames, ext):
        d = cv2.imread(rb['depth_image'][f], -1)[::pix, ::pix] * 1e-3
        v, u = np.nonzero((d > 0) & (d < max_range))
        z = d[v, u]
        cam = np.linalg.inv(rb['intrinsics'][f]) @ np.stack((u * pix * z, v * pix * z, z))
        pts.append((E[:3, :3] @ cam).T + E[:3, 3])
    return np.concatenate(pts)


def height_map(p, bounds, shape, min_points=3):
    """(height, count): median point height per cell and the point count; height NaN where count < min_points."""
    r = np.floor((bounds['xbound'][1] - p[:, 0]) / bounds['xbound'][2]).astype(int)
    c = np.floor((bounds['ybound'][1] - p[:, 1]) / bounds['ybound'][2]).astype(int)
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    cell, z = r[ok] * shape[1] + c[ok], p[ok, 2]
    order = np.lexsort((z, cell))
    cell, z = cell[order], z[order]
    ids, start, count = np.unique(cell, return_index=True, return_counts=True)
    # median of each sorted run: mean of its two middle elements
    med = (z[start + (count - 1) // 2] + z[start + count // 2]) / 2
    h, n = np.full(shape[0] * shape[1], np.nan), np.zeros(shape[0] * shape[1], int)
    h[ids], n[ids] = med, count
    h[n < min_points] = np.nan
    return h.reshape(shape), n.reshape(shape)


def features(h, res=0.1, plane_k=5, min_cells=6):
    """step (m): max - min height in the 3x3 neighbourhood (30 cm);
    slope (deg) and roughness (m, std of residuals) of a least-squares plane over the plane_k x plane_k neighbourhood.
    Zhu et al. 2024 Sec. 2.3 (height difference, slope, flatness). NaN where the cell or its neighbourhood lacks data."""
    # shortcut: slope is relative to the rover base (the dataloader keeps heading only), not gravity; add IMU gravity when driving real slopes
    valid = np.isfinite(h)
    step = maximum_filter(np.where(valid, h, -np.inf), 3) - minimum_filter(np.where(valid, h, np.inf), 3)
    step = np.where(valid, step, np.nan)

    k = plane_k // 2
    W = sliding_window_view(np.pad(h, k, constant_values=np.nan), (plane_k, plane_k))  # (R, C, k, k)
    m = np.isfinite(W)
    z = np.where(m, W, 0.)
    o = np.arange(-k, k + 1) * res
    X, Y = np.meshgrid(o, o, indexing='ij')
    A = np.stack([X, Y, np.ones_like(X)], -1)  # (k, k, 3)
    Am = A * m[..., None]
    AtA = np.einsum('rcija,ijb->rcab', Am, A)
    Atz = np.einsum('rcija,rcij->rca', Am, z)
    n = m.sum((2, 3))
    good = valid & (n >= min_cells)
    AtA[~good] = np.eye(3)
    coef = np.linalg.solve(AtA, Atz[..., None])[..., 0]
    slope = np.degrees(np.arctan(np.hypot(coef[..., 0], coef[..., 1])))
    resid = np.where(m, z - np.einsum('ija,rca->rcij', A, coef), 0.)
    rough = np.sqrt((resid ** 2).sum((2, 3)) / np.maximum(n, 1))
    return step, np.where(good, slope, np.nan), np.where(good, rough, np.nan)


# Step e (ROADMAP Change 2): rover climbs a 20 cm step and 50 deg uphill on firm ground; slope ramp leaves
# margin for loose sand and side tilt (side-tilt limit not confirmed yet).
STEP_RAMP_M = (0.08, 0.20)
SLOPE_RAMP_DEG = (20., 40.)
GEO_RANGE_M = 3.  # beyond this the depth is too noisy; the learned cost covers far range


def geometry_cost(step, slope):
    """0..1 per cell, linear between the ramp ends; uses whichever of step/slope has data (NaN only if neither)."""
    ramp = lambda x, lo, hi: np.clip((x - lo) / (hi - lo), 0, 1)  # noqa: E731
    return np.fmax(ramp(step, *STEP_RAMP_M), ramp(slope, *SLOPE_RAMP_DEG))


def cell_distance(bounds, shape):
    """Distance (m) of each cell centre from the rover origin, same cell layout as height_map."""
    x = bounds['xbound'][1] - (np.arange(shape[0]) + .5) * bounds['xbound'][2]
    y = bounds['ybound'][1] - (np.arange(shape[1]) + .5) * bounds['ybound'][2]
    return np.hypot(*np.meshgrid(x, y, indexing='ij'))


def combine(learned, geo_cost, dist, max_range=GEO_RANGE_M):
    """Worst wins: max(learned, geometry); cells beyond max_range or without geometry keep the learned cost."""
    g = np.where(dist <= max_range, geo_cost, np.nan)
    return np.where(np.isfinite(g), np.maximum(learned, g), learned)
