#!/usr/bin/env python3
"""Contact sheet per mixed-tag bag: an RGB thumbnail every 2 s, stamped with seconds since
the bag's first RGB frame (the time base of terrain_segments.csv).
Usage: python contact_sheets.py [session]  -> contact_sheets/<bag>.jpg"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from rosbags.highlevel import AnyReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'preprocessing_validation'))
from load_sources import REPO, bag_path, stamp  # noqa: E402

RGB = '/rover/zed2i/rgb/image_rect_color/compressed'
STEP_S, COLS, W, H = 2.0, 8, 240, 135


def sheet(session, bag):
    thumbs, t0, next_t = [], None, 0.0
    with AnyReader([bag_path(session, bag)]) as reader:
        conns = [c for c in reader.connections if c.topic == RGB]
        for conn, _, raw in reader.messages(connections=conns):
            msg = reader.deserialize(raw, conn.msgtype)
            t0 = stamp(msg) if t0 is None else t0
            t = (stamp(msg) - t0) / 1e9
            if t < next_t:
                continue
            img = cv2.resize(cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR), (W, H))
            cv2.putText(img, f'{t:.0f} s', (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4)
            cv2.putText(img, f'{t:.0f} s', (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            thumbs.append(img)
            next_t += STEP_S
    thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % COLS)
    rows = [np.hstack(thumbs[i:i + COLS]) for i in range(0, len(thumbs), COLS)]
    out = HERE / 'contact_sheets' / f'{bag}.jpg'
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f'{bag}: {len(thumbs)} thumbs, {t:.0f} s -> {out.relative_to(HERE)}')


if __name__ == '__main__':
    with (REPO / 'data' / 'manifest.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    # Optional session argument: that session's mixed bags, any split (e.g. the held-out 2026-10-17_ucu-cinema).
    session = sys.argv[1] if len(sys.argv) > 1 else None
    mixed = [r for r in rows if ';' in r['terrain'] and (r['session'] == session if session else r['split'] in ('train', 'val'))]
    for r in mixed:
        sheet(r['session'], r['bag'])
