"""The image to watch while driving: the camera next to the cost map(s)."""
import cv2
import numpy as np


def render(rgb, maps, bounds, height=360, observed=None):
    """RGB (H, W, 3) uint8 and [(label, (X, Y) cost)] -> one RGB uint8 image.

    Each map is drawn as seen from above: forward up, left on the left; green = smooth, red = rough.
    Grey = not seen by the camera (observed is the (X, Y) mask). The white circle is the rover (base_footprint)."""
    panels = [cv2.resize(rgb, (round(rgb.shape[1] * height / rgb.shape[0]), height),
                         interpolation=cv2.INTER_AREA)]
    (x0, x1, _), (y0, y1, _) = bounds['xbound'], bounds['ybound']
    for label, cost in maps:
        nx, ny = cost.shape
        width = round(height * ny / nx)
        cost = np.clip(cost, 0, 1)
        color = (np.stack([cost, 1 - cost, np.zeros_like(cost)], -1) * 255).astype(np.uint8)
        if observed is not None:
            color[~observed] = 90
        panel = cv2.resize(color, (width, height), interpolation=cv2.INTER_NEAREST)
        # Model row of x = 0 and column of y = 0 (row 0 = x1, column 0 = y1; see geometry.occupancy_layout)
        row, col = x1 / (x1 - x0) * (nx - 1), y1 / (y1 - y0) * (ny - 1)
        cv2.circle(panel, (round((col + 0.5) * width / ny), round((row + 0.5) * height / nx)), 6, (255, 255, 255), 2)
        cv2.putText(panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        panels.append(panel)
    return np.ascontiguousarray(np.hstack(panels))
