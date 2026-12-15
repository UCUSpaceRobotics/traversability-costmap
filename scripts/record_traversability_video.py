#!/usr/bin/env python3
"""Record the live traversability node: a video of its picture and the metrics of the run.

Files, all next to --output (video.mp4):
  video.mp4            the picture (camera next to the cost map(s)), 10 fps in real time: a frame is held until
                       the next map arrives, so a slow model shows as a frozen picture. Frame times are header stamps.
  video.mp4.summary.txt  the numbers to read first (also printed): speed, lateness, memory, warnings
  video.mp4.metrics.csv  one row per map: time, inference ms, ms per model, map age, speed, GPU memory (PyTorch's peak)
  video.mp4.resources.csv  once a second: CPU %, RAM, and the GPU (tegrastats on a Jetson, else nvidia-smi) if found
  video.mp4.status.txt   every status message of the node (including the warnings)
  video.mp4.model.txt    the models the node ran: checkpoints (size, sha256), precision (fp16/fp32), device, config, torch
  video.mp4.tegrastats.txt  the Jetson's own tegrastats log (GPU load, temperatures, power, RAM), if the video command
                         could run tegrastats on the Jetson host (it is not inside the container)

Times in the summary are wall-clock times of this computer: do not use them for a bag played slower or faster than
real time (the video itself follows the stamps and is fine).

Needs ROS 2 (rclpy), OpenCV and numpy. Normally started by `scripts/deploy_traversability.sh video`, which runs it
in the rover container and copies the files to the laptop. Stops after --seconds, or on Ctrl+C.

    python3 record_traversability_video.py --output run.mp4 --seconds 120
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String

RESOURCE_COLUMNS = ('t_s', 'cpu_pct', 'ram_used_mb', 'ram_total_mb', 'gpu_util_pct', 'gpu_mem_mb', 'gpu_temp_c',
                    'power_mw')


def read_cpu():
    """(busy, total) jiffies of all CPUs from /proc/stat."""
    with open('/proc/stat') as handle:
        values = [int(v) for v in handle.readline().split()[1:]]
    return sum(values) - values[3] - values[4], sum(values)   # not idle, not iowait


def read_ram():
    """(used, total) in MB from /proc/meminfo. On a Jetson the GPU shares this memory."""
    info = {}
    with open('/proc/meminfo') as handle:
        for line in handle:
            key, value = line.split(':')
            info[key] = int(value.split()[0]) / 1024
    return info['MemTotal'] - info['MemAvailable'], info['MemTotal']


def parse_tegrastats(line):
    """One tegrastats line -> {gpu_util_pct, gpu_temp_c, power_mw}; missing fields are left out."""
    out = {}
    for key, pattern in (('gpu_util_pct', r'GR3D_FREQ (\d+)%'), ('gpu_temp_c', r'(?:gpu|GPU)@([\d.]+)C'),
                         ('power_mw', r'VDD_IN (\d+)mW'), ('tj_temp_c', r'tj@([\d.]+)C'),
                         ('ram_used_mb', r'RAM (\d+)/\d+MB'), ('ram_total_mb', r'RAM \d+/(\d+)MB'),
                         ('swap_used_mb', r'SWAP (\d+)/\d+MB')):
        match = re.search(pattern, line)
        if match:
            out[key] = float(match.group(1))
    return out


def read_tegrastats_file(path):
    """The tegrastats log the video command streamed into the container -> one dict per line ([] if none)."""
    try:
        with open(path) as handle:
            return [row for row in (parse_tegrastats(line) for line in handle) if row]
    except OSError:
        return []


class Resources(threading.Thread):
    """Samples CPU, RAM and (if a tool is found) the GPU once a second."""

    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.rows, self.stop = path, [], threading.Event()
        self.tegrastats = shutil.which('tegrastats')
        self.nvidia_smi = shutil.which('nvidia-smi')
        self.tool = 'tegrastats' if self.tegrastats else 'nvidia-smi' if self.nvidia_smi else None
        self.latest = {}                 # the newest tegrastats values (a reader thread keeps them current)
        self.process = None

    def gpu_nvidia_smi(self):
        try:
            text = subprocess.run([self.nvidia_smi, '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                                   '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            util, mem, temp, power = [float(v) for v in text.strip().split('\n')[0].split(',')]
            return {'gpu_util_pct': util, 'gpu_mem_mb': mem, 'gpu_temp_c': temp, 'power_mw': power * 1000}
        except (OSError, ValueError, subprocess.SubprocessError):
            return {}

    def read_tegrastats(self):
        for line in self.process.stdout:
            self.latest = parse_tegrastats(line)
            if self.stop.is_set():
                return

    def run(self):
        if self.tool == 'tegrastats':
            self.process = subprocess.Popen([self.tegrastats, '--interval', '1000'], stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self.read_tegrastats, daemon=True).start()
        start, (busy0, total0) = time.monotonic(), read_cpu()
        while not self.stop.wait(1.0):
            busy, total = read_cpu()
            used, ram_total = read_ram()
            gpu = self.latest if self.tool == 'tegrastats' else self.gpu_nvidia_smi() if self.tool else {}
            self.rows.append({'t_s': time.monotonic() - start, 'cpu_pct': 100 * (busy - busy0) / max(total - total0, 1),
                              'ram_used_mb': used, 'ram_total_mb': ram_total, **gpu})
            busy0, total0 = busy, total
        if self.process:
            self.process.terminate()
        with open(self.path, 'w') as handle:
            handle.write(','.join(RESOURCE_COLUMNS) + '\n')
            for row in self.rows:
                handle.write(','.join('' if row.get(c) is None else f'{row[c]:.1f}' for c in RESOURCE_COLUMNS) + '\n')


def model_info():
    """Text describing the running node's models: its parameters, the checkpoint files and torch. Never raises."""
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
        except Exception:
            return ''

    node = next((n for n in run(['ros2', 'node', 'list']).split() if n.endswith('/traversability')), '')
    if not node:
        return 'The traversability node was not found: no model information.\n'
    params = {}
    for line in run(['ros2', 'param', 'dump', node]).splitlines():
        key, _, value = line.strip().partition(': ')
        if value:
            params[key] = value.strip().strip("'\"")
    lines = [f'node: {node}']
    for key in ('precision', 'device', 'model_config', 'model_label', 'compare_label', 'max_rate_hz', 'pixel_step'):
        if key in params:
            lines.append(f'{key}: {params[key]}')
    for key in ('checkpoint', 'compare_checkpoint'):
        path = params.get(key, '')
        if not path:
            continue
        if not os.path.isabs(path):
            path = os.path.join(params.get('repo_root', ''), path)
        if os.path.isfile(path):
            digest = hashlib.sha256()
            with open(path, 'rb') as handle:
                for block in iter(lambda: handle.read(1 << 20), b''):
                    digest.update(block)
            lines.append(f'{key}: {path} ({os.path.getsize(path)} bytes, sha256 {digest.hexdigest()[:16]})')
        else:
            lines.append(f'{key}: {path} (file not found here)')
    versions = run(['python3', '-c', 'import torch; print(torch.__version__, torch.version.cuda)']).split()
    if versions:
        lines.append(f'torch: {versions[0]} (CUDA {versions[1] if len(versions) > 1 else "?"})')
    return '\n'.join(lines) + '\n'


class Recorder(Node):

    def __init__(self, args):
        super().__init__('traversability_video')
        self.args = args
        self.writer = None
        self.t0 = self.last_t = None        # ns: stamp of the first frame, of the newest frame
        self.written = 0                    # frames in the video
        self.frame = None
        self.received = 0
        self.started = time.monotonic()
        self.maps = []                      # one dict per "ok" status: the node's own numbers
        self.warnings = Counter()
        self.input_times = []               # wall time of every camera_info: the camera's frame rate
        self.status = open(args.output + '.status.txt', 'w')
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(CompressedImage, args.topic, self.on_image, qos)
        self.create_subscription(String, args.status_topic, self.on_status, qos)
        # Light (no pixels): one message per camera frame, so it counts the frames without loading the Jetson.
        self.create_subscription(CameraInfo, args.camera_info_topic, self.on_input, qos_profile_sensor_data)
        self.tegra_path = args.tegrastats_file
        self.tegra_rows = []
        self.resources = Resources(args.output + '.resources.csv')
        self.resources.start()
        self.get_logger().info(f'recording {args.topic} to {args.output} at {args.fps} fps; '
                               f'resources: {self.resources.tool or "CPU and RAM only (no tegrastats or nvidia-smi)"}')

    def on_input(self, _):
        self.input_times.append(time.monotonic() - self.started)

    def on_image(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            self.get_logger().warning('undecodable image skipped', throttle_duration_sec=5.0)
            return
        t = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(self.args.output, cv2.VideoWriter_fourcc(*'mp4v'), self.args.fps,
                                          (width, height))
            if not self.writer.isOpened():
                raise RuntimeError('OpenCV cannot write MP4 here (no encoder): try --output file.avi')
            self.t0 = t
        elif t < self.last_t - 1_000_000_000:   # time went backwards (a bag started again): go on from here
            self.t0 = t - int(self.written * 1e9 / self.args.fps)
        self.last_t = t
        index = int((t - self.t0) * self.args.fps / 1e9)
        while self.written < index:             # hold the previous picture until this one is due
            self.writer.write(self.frame)
            self.written += 1
        if index >= self.written:
            self.writer.write(frame)
            self.written += 1
        self.frame, self.received = frame, self.received + 1

    def on_status(self, msg):
        now = time.monotonic() - self.started
        self.status.write(f'{now:8.2f} s  {msg.data}\n')
        text = msg.data
        if not text.startswith('ok:'):
            self.warnings[re.sub(r'\d+(\.\d+)?', 'N', text)] += 1
            return
        number = lambda pattern: [float(v) for v in re.findall(pattern, text)]
        speed = number(r'speed ([\d.]+) m/s')
        mem = number(r'gpu mem (\d+) MB')
        self.maps.append({'t_s': now, 'inference_ms': number(r'inference (\d+) ms')[0],
                          'age_ms': number(r'map age (\d+) ms')[0], 'models_ms': number(r'model (\d+) ms'),
                          'speed': speed[0] if speed else None, 'gpu_mem_mb': mem[0] if mem else None})

    def summary(self):
        lines = []
        add = lines.append

        def stats(values, unit):
            v = np.asarray(values, float)
            return f'median {np.median(v):.0f}, 95th percentile {np.percentile(v, 95):.0f}, max {v.max():.0f} {unit}'

        duration = time.monotonic() - self.started
        add(f'Recording: {duration:.0f} s, {len(self.maps)} maps, {self.written / self.args.fps:.1f} s of video')
        if self.maps:
            times = np.array([m['t_s'] for m in self.maps])
            gaps = np.diff(times)
            span = max(times[-1] - times[0], 1e-9)
            add('')
            add('SPEED (is it fast enough?)')
            add(f'  maps per second: {(len(times) - 1) / span:.2f}')
            if self.input_times:
                inp = np.array(self.input_times)
                inp_rate = (len(inp) - 1) / max(inp[-1] - inp[0], 1e-9)
                add(f'  camera frames per second: {inp_rate:.2f}  ->  maps per frame {((len(times) - 1) / span) / inp_rate:.2f} '
                    '(1.00 = no frame skipped)')
            else:
                add('  camera frames per second: no camera_info received, so the camera rate is unknown')
            if len(gaps):
                add(f'  time between maps: {stats(gaps * 1000, "ms")}')
                add(f'  gaps over 0.5 s: {int((gaps > 0.5).sum())}')
            add(f'  inference per map (all models together): {stats([m["inference_ms"] for m in self.maps], "ms")}')
            per_model = [m['models_ms'] for m in self.maps if m['models_ms']]
            for i in range(max((len(m) for m in per_model), default=0)):
                add(f'    model {i + 1} alone: {stats([m[i] for m in per_model if len(m) > i], "ms")}')
            add(f'  map age when published: {stats([m["age_ms"] for m in self.maps], "ms")}   '
                '(grows steadily = the node is falling behind)')
            speeds = [m['speed'] for m in self.maps if m['speed'] is not None]
            if speeds:
                add(f'  rover speed seen by the vibration model: {stats([s * 100 for s in speeds], "cm/s")}')
        else:
            add('No "ok" status received: no map was made (see the warnings below).')
        add('')
        add('MEMORY AND LOAD (does it fit?)')
        mems = [m['gpu_mem_mb'] for m in self.maps if m['gpu_mem_mb'] is not None]
        if mems:
            add(f'  GPU memory held by PyTorch (peak, the models only): {max(mems):.0f} MB')
        rows = self.resources.rows
        tegra = self.tegra_rows
        if tegra:
            col = lambda key: [r[key] for r in tegra if r.get(key) is not None]
            add(f'  Jetson, from tegrastats on the host ({len(tegra)} samples, one per second):')
            for key, label, unit in (('gpu_util_pct', 'GPU load', '%'), ('gpu_temp_c', 'GPU temperature', 'C'),
                                     ('tj_temp_c', 'hottest point (tj) temperature', 'C'), ('power_mw', 'whole-board power', 'mW'),
                                     ('swap_used_mb', 'swap used', 'MB')):
                if col(key):
                    add(f'    {label}: mean {np.mean(col(key)):.0f}, peak {np.max(col(key)):.0f} {unit}')
            if col('ram_used_mb'):
                add(f'    RAM used (shared with the GPU): peak {np.max(col("ram_used_mb")):.0f} of {col("ram_total_mb")[0]:.0f} MB')
        if rows:
            col = lambda key: [r[key] for r in rows if r.get(key) is not None]
            add(f'  CPU load of the whole computer: mean {np.mean(col("cpu_pct")):.0f} %, peak {np.max(col("cpu_pct")):.0f} %')
            add(f'  RAM used: peak {np.max(col("ram_used_mb")):.0f} of {rows[0]["ram_total_mb"]:.0f} MB '
                '(on a Jetson the GPU uses this same memory)')
            if self.resources.tool and not tegra:
                for key, label, unit in (('gpu_util_pct', 'GPU load', '%'), ('gpu_mem_mb', 'GPU memory in use (whole GPU)', 'MB'),
                                         ('gpu_temp_c', 'GPU temperature', 'C'), ('power_mw', 'power', 'mW')):
                    if col(key):
                        add(f'  {label}: mean {np.mean(col(key)):.0f}, peak {np.max(col(key)):.0f} {unit}')
                if not any(col(k) for k in ('gpu_util_pct', 'gpu_mem_mb', 'gpu_temp_c', 'power_mw')):
                    add(f'  GPU: {self.resources.tool} gave no data (is the GPU driver loaded?)')
            elif not tegra:
                add('  GPU: neither tegrastats nor nvidia-smi is in this container; run tegrastats on the Jetson in another '
                    'terminal during the recording')
        add('')
        add('WARNINGS FROM THE NODE (numbers replaced by N)')
        if self.warnings:
            for text, count in self.warnings.most_common():
                add(f'  {count} x {text}')
        else:
            add('  none')
        return '\n'.join(lines) + '\n'

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.status.close()
        self.resources.stop.set()
        self.resources.join(timeout=5)
        if self.tegra_path:
            self.tegra_rows = read_tegrastats_file(self.tegra_path)
        with open(self.args.output + '.metrics.csv', 'w') as handle:
            handle.write('t_s,inference_ms,models_ms,map_age_ms,speed_mps,gpu_mem_peak_mb\n')
            for m in self.maps:
                models = ' '.join(f'{v:.0f}' for v in m['models_ms'])
                speed = '' if m['speed'] is None else f'{m["speed"]:.2f}'
                mem = '' if m['gpu_mem_mb'] is None else f'{m["gpu_mem_mb"]:.0f}'
                handle.write(f'{m["t_s"]:.2f},{m["inference_ms"]:.0f},{models},{m["age_ms"]:.0f},{speed},{mem}\n')
        with open(self.args.output + '.model.txt', 'w') as handle:
            handle.write(self.model_text)
        text = 'MODELS\n' + ''.join('  ' + line + '\n' for line in self.model_text.splitlines()) + '\n' + self.summary()
        with open(self.args.output + '.summary.txt', 'w') as handle:
            handle.write(text)
        print('\n' + text)
        self.get_logger().info(f'{self.received} pictures in {self.written} video frames saved to {self.args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', default='traversability.mp4', help='video file (default %(default)s)')
    parser.add_argument('--topic', default='/rover/traversability/image/compressed')
    parser.add_argument('--status-topic', default='/rover/traversability/status')
    parser.add_argument('--camera-info-topic', default='/rover/zed2i/rgb/camera_info',
                        help='counts the camera frames (the node reads the same topic)')
    parser.add_argument('--tegrastats-file', default='',
                        help='tegrastats log streamed in by the video command (read when the recording ends)')
    parser.add_argument('--fps', type=float, default=10.0, help='frame rate of the video (default %(default)s)')
    parser.add_argument('--seconds', type=float, default=0.0, help='stop after this long (0 = until Ctrl+C)')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = Recorder(args)
    node.model_text = model_info()
    end = time.monotonic() + args.seconds if args.seconds > 0 else None
    try:
        while rclpy.ok() and (end is None or time.monotonic() < end):
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
