#!/usr/bin/env python3
"""30 s RGB clip with labels overlaid (E7). t is seconds since the bag's first RGB frame.
Usage: python video.py <session> <bag> <t_start> <label> [<label> ...]  -> video_<labels>.mp4"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rosbags.highlevel import AnyReader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'preprocessing_validation'))
from load_sources import bag_path, stamp  # noqa: E402

RGB = '/rover/zed2i/rgb/image_rect_color/compressed'
W, H, FPS, DUR = 960, 540, 15, 30.0


def main(session, bag, t_start, labels):
    t_start = float(t_start)
    seg = pd.read_csv(HERE / 'terrain_segments.csv').query('bag == @bag')
    terrain = lambda t: next((r.terrain for r in seg.itertuples() if r.t_start <= t <= r.t_end), '-')  # noqa: E731
    from analyse import load_all  # E5 labels need the all-bag normalization
    d = load_all()[0]
    win = d[d.bag == bag]
    out = HERE / f"video_{'_'.join(labels)}.mp4"
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                           '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', str(out)],
                          stdin=subprocess.PIPE)
    t0, next_t, frames = None, t_start, 0
    with AnyReader([bag_path(session, bag)]) as reader:
        for conn, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic == RGB]):
            msg = reader.deserialize(raw, conn.msgtype)
            t0 = stamp(msg) if t0 is None else t0
            t = (stamp(msg) - t0) / 1e9
            if t > t_start + DUR:
                break
            while next_t <= t and next_t < t_start + DUR:  # repeat frames to a constant 15 fps
                img = cv2.resize(cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR), (W, H))
                past = win[(win.t_s <= t) & (win.t_s >= t - 20)]
                cv2.rectangle(img, (0, H - 150), (W, H), (25, 25, 25), -1)
                cv2.rectangle(img, (0, 0), (W, 40), (25, 25, 25), -1)
                cv2.putText(img, f'{bag}  t={t:6.1f} s  annotated terrain: {terrain(t - 1.5)}', (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
                for k, (lab, col) in enumerate(zip(labels, [(224, 125, 37), (48, 114, 244)])):  # BGR of #257de0, #f47230
                    v = past[lab].dropna()
                    txt = f'{lab} = {v.iloc[-1]:.2f}' if len(v) else f'{lab} = n/a'
                    cv2.putText(img, txt, (10, H - 115 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, .7, col, 2)
                    pts = [(int(260 + (tt - t + 20) / 20 * (W - 280)), int(H - 10 - vv * 130)) for tt, vv in zip(past.t_s, past[lab]) if np.isfinite(vv)]
                    for p in pts:
                        cv2.circle(img, p, 2, col, -1)
                cv2.putText(img, 'last 20 s, 0..1', (W - 160, H - 130), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 200, 200), 1)
                ff.stdin.write(img.tobytes())
                frames += 1
                next_t += 1 / FPS
    ff.stdin.close()
    ff.wait()
    print(f'{out.name}: {frames} frames, {frames / FPS:.1f} s')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
