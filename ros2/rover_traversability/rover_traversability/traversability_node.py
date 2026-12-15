"""Live traversability map from the ZED 2i, to watch while driving (not used by Nav2).

    zed2i/rgb/image_rect_color         sensor_msgs/Image (bgra8, bgr8, rgba8 or rgb8)    in
    zed2i/depth/depth_registered       sensor_msgs/Image (32FC1 m or 16UC1 mm)           in
    zed2i/rgb/camera_info              sensor_msgs/CameraInfo                             in
    odom                               nav_msgs/Odometry, odom -> base_footprint (EKF)    in
    /tf, /tf_static                    camera pose in base_footprint at each image time   in
    traversability/costmap             nav_msgs/OccupancyGrid in base_footprint, 0 = smooth .. 100 = rough, -1 = not seen
    traversability/costmap_nu          the second map of a (mu, nu) model (1 - nu, angular); not published otherwise
    traversability/compare/costmap     the same for a second model (compare_checkpoint); not published without one
    traversability/compare/costmap_nu  ... and its second map, if that model is a (mu, nu) model
    traversability/image               sensor_msgs/Image: camera next to the cost map(s)
    traversability/image/compressed    the same as JPEG, for viewing on the laptop over Wi-Fi
    traversability/status              std_msgs/String: model, speed used, latency, or why there is no map

Inputs are prepared as for training (see geometry.py): RGB and depth paired by header stamp, RGB resized
with INTER_AREA, depth voxelized at full resolution, camera poses from odometry interpolated at image time
(never extrapolated) with the converter's own code, camera-to-base from TF at image time. Every RGB-D pair
enters the window of the last TIME_LENGTH frames; the model runs on the newest window whenever it is free,
so slow inference skips windows, never frames.

With compare_checkpoint set, a second model runs on exactly the same prepared window (same frames, depth
points, poses, speed), one after the other on the same GPU: the two maps differ only by the model.
"""
import os
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
import torch
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from rover_traversability import geometry, view
from rover_traversability.model import Model, add_repo_to_path


@dataclass
class Frame:
    stamp: int                 # RGB header stamp, ns
    frame_id: str              # optical camera frame
    rgb: np.ndarray            # full-size RGB, for the viewing image
    color: np.ndarray          # (3, H, W) model input
    K: np.ndarray              # intrinsics of `color`
    points: object             # (3, N) depth points in the camera frame: numpy, then a tensor on the device
    cam2base: np.ndarray = None


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class TraversabilityNode(Node):

    def __init__(self):
        super().__init__('traversability')

        def param(name, default):
            return self.declare_parameter(name, default).value

        repo = param('repo_root', '/opt/traversability')

        def repo_path(value):
            return value if os.path.isabs(value) else os.path.join(repo, value)

        add_repo_to_path(repo)
        from src.make_npz import get_extrinsics_original   # preprocessing/src: the converter's pose convention
        from src.validation import ValidationLimits
        self.get_extrinsics = get_extrinsics_original

        config, device, precision = (repo_path(param('model_config', 'wayfaster/configs/temporal_model.yaml')),
                                     param('device', 'cuda'), param('precision', 'fp32'))
        self.model = Model(repo_path(param('checkpoint', 'checkpoints/model.ckpt')), config, device, precision)
        self.models = [self.model]   # the first one sets the input size, grid and window length for all
        self.labels = [param('model_label', 'model')]
        compare = param('compare_checkpoint', '')
        if compare:   # same config, so both models take exactly the same inputs
            self.models.append(Model(repo_path(compare), config, device, precision))
            self.labels.append(param('compare_label', 'compare'))
        self.base_frame = param('base_frame', 'base_footprint')
        self.odom_frame = param('odom_frame', 'odom')
        self.camera_frame = param('camera_frame', '')   # '' = frame_id of the RGB images
        self.tolerance = int(param('sync_tolerance_ms', 0.0) * 1e6)
        self.max_frame_gap = int(param('max_frame_gap', 0.5) * 1e9)
        self.limits = ValidationLimits(max_odom_gap=param('max_odom_gap', 0.2),
                                       max_odom_offset=param('max_odom_offset', 0.075),
                                       max_frame_gap=self.max_frame_gap / 1e9)
        self.pixel_step = param('pixel_step', 1)
        max_rate = param('max_rate_hz', 0.0)
        self.min_period = 1.0 / max_rate if max_rate > 0 else 0.0
        self.stop_speed = param('stop_speed', 0.2)
        self.min_speed = param('min_speed', 0.3)
        self.max_speed = param('max_speed', 1.0)
        self.turn_rate_source = param('turn_rate_source', 'zero')
        self.mark_unobserved = param('mark_unobserved', True)
        self.image_height = param('image_height', 360)
        self.jpeg_quality = param('jpeg_quality', 80)
        if self.turn_rate_source not in ('zero', 'odom'):
            raise ValueError(f"turn_rate_source must be 'zero' or 'odom', got {self.turn_rate_source!r}")

        self.layout = geometry.occupancy_layout(self.model.bounds)
        self.lock = threading.Lock()
        self.pair_lock = threading.Lock()
        self.K = None
        self.pending = {'rgb': deque(maxlen=8), 'depth': deque(maxlen=8)}
        self.frames = deque(maxlen=self.model.frames)
        self.odom = deque(maxlen=400)   # (stamp ns, position xyz, quaternion wxyz, v, w); 20 s at 20 Hz
        self.done = 0                   # stamp of the newest frame of the last window handled
        self.started = self.get_clock().now().nanoseconds
        self.last_run = 0.0
        self.waiting_since = None       # wall time since which odometry or TF has been missing
        self.last_speed = self.min_speed   # until the rover has driven for the first time

        # Every frame matters (the window needs consecutive frames), so images are reliable by default; set
        # best_effort if the camera publishes best effort (a reliable subscriber would then receive nothing).
        reliability = param('image_reliability', 'reliable')
        if reliability not in ('reliable', 'best_effort'):
            raise ValueError(f"image_reliability must be 'reliable' or 'best_effort', got {reliability!r}")
        image_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE if reliability == 'reliable'
                               else ReliabilityPolicy.BEST_EFFORT)

        self.tf = Buffer()
        # /tf runs at 200+ Hz: its own node and thread keep it out of this node's executor.
        self.tf_listener = TransformListener(self.tf, None, spin_thread=True)
        inputs = ReentrantCallbackGroup()   # images and odometry are handled in parallel, not one after the other
        # Raw images from the camera, or the JPEG / compressedDepth topics (what the recorder stores, for replaying a bag).
        self.compressed = param('input_compressed', False)
        image_type = CompressedImage if self.compressed else Image
        rgb_topic = param('rgb_topic', 'zed2i/rgb/image_rect_color')
        depth_topic = param('depth_topic', 'zed2i/depth/depth_registered')
        rgb_topic_compressed = param('rgb_compressed_topic', 'zed2i/rgb/image_rect_color/compressed')
        depth_topic_compressed = param('depth_compressed_topic', 'zed2i/depth/depth_registered/compressedDepth')
        self.create_subscription(image_type, rgb_topic_compressed if self.compressed else rgb_topic,
                                 lambda msg: self.on_image('rgb', msg), image_qos, callback_group=inputs)
        self.create_subscription(image_type, depth_topic_compressed if self.compressed else depth_topic,
                                 lambda msg: self.on_image('depth', msg), image_qos, callback_group=inputs)
        self.create_subscription(CameraInfo, param('camera_info_topic', 'zed2i/rgb/camera_info'),
                                 self.on_camera_info, qos_profile_sensor_data, callback_group=inputs)
        self.create_subscription(Odometry, param('odom_topic', 'odom'), self.on_odom, 50, callback_group=inputs)
        # One cost map per model output: the vibration model has one, the (mu, nu) model two.
        topics = [[param('costmap_topic', 'traversability/costmap'), param('costmap_nu_topic', 'traversability/costmap_nu')],
                  [param('compare_costmap_topic', 'traversability/compare/costmap'),
                   param('compare_costmap_nu_topic', 'traversability/compare/costmap_nu')]]
        self.costmap_pubs = [[self.create_publisher(OccupancyGrid, topic, 1)
                              for topic in names[:1 if model.vibration else 2]]
                             for model, names in zip(self.models, topics)]
        self.image_pub = self.create_publisher(Image, param('image_topic', 'traversability/image'), 1)
        self.jpeg_pub = self.create_publisher(CompressedImage, param('compressed_image_topic', 'traversability/image/compressed'), 1)
        self.status_pub = self.create_publisher(String, param('status_topic', 'traversability/status'), 1)
        # Inference in its own group, so images and odometry keep arriving while it runs.
        self.create_timer(0.02, self.tick, callback_group=MutuallyExclusiveCallbackGroup())

        kinds = ', '.join(f"{label}: {'vibration cost' if m.vibration else '(mu, nu)'}"
                          for label, m in zip(self.labels, self.models))
        self.get_logger().info(f'model(s) on {self.model.device} ({kinds}); waiting for {self.model.frames} RGB-D frames')

    # ---------- inputs ----------

    def on_camera_info(self, msg):
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        if abs(np.linalg.det(K)) > 1e-8:
            self.K = K

    def on_odom(self, msg):
        if (msg.header.frame_id.lstrip('/'), msg.child_frame_id.lstrip('/')) != (self.odom_frame, self.base_frame):
            self.report(f'odometry is {msg.header.frame_id} -> {msg.child_frame_id}, '
                        f'expected {self.odom_frame} -> {self.base_frame}; ignored', warn=True)
            return
        p, q, twist = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        stamp = stamp_ns(msg.header.stamp)
        with self.lock:
            if self.odom and stamp < self.odom[-1][0] - self.max_frame_gap:
                self.odom.clear()   # time went backwards (a bag started again)
            if not self.odom or stamp > self.odom[-1][0]:
                self.odom.append((stamp, (p.x, p.y, p.z), (q.w, q.x, q.y, q.z), twist.linear.x, twist.angular.z))

    def on_image(self, kind, msg):
        """Pair RGB and depth by header stamp (training: exact stamps, sync_tolerance_ms 0)."""
        stamp = stamp_ns(msg.header.stamp)
        other = 'depth' if kind == 'rgb' else 'rgb'
        with self.pair_lock:   # the RGB and the depth callback may run at the same time
            for i, (other_stamp, other_msg) in enumerate(self.pending[other]):
                if abs(other_stamp - stamp) <= self.tolerance:
                    del self.pending[other][i]
                    break
            else:
                self.pending[kind].append((stamp, msg))
                return
        rgb, depth = (msg, other_msg) if kind == 'rgb' else (other_msg, msg)
        self.add_frame(rgb, depth)

    def add_frame(self, rgb_msg, depth_msg):
        if self.K is None:
            self.report('no camera_info yet', warn=True)
            return
        try:
            if self.compressed:
                rgb = geometry.rgb_from_compressed(rgb_msg)
                depth = geometry.depth_mm_from_compressed(depth_msg)
            else:
                rgb = geometry.rgb_from_msg(rgb_msg)
                depth = geometry.depth_mm_from_msg(depth_msg)
            if depth.shape != rgb.shape[:2]:
                raise ValueError(f'depth {depth.shape} and RGB {rgb.shape[:2]} sizes differ (need registered depth)')
            color, K = geometry.prep_rgb(rgb, self.K, self.model.input_size)
        except ValueError as error:
            self.report(f'frame dropped: {error}', warn=True)
            return
        frame = Frame(stamp_ns(rgb_msg.header.stamp), (self.camera_frame or rgb_msg.header.frame_id).lstrip('/'),
                      rgb, color, K, geometry.camera_points(depth, self.K, self.pixel_step))
        with self.lock:
            if self.frames and frame.stamp < self.frames[-1].stamp - self.max_frame_gap:
                self.report('time went backwards (bag started again?): window restarted', warn=True)
                self.frames.clear()
                self.done = 0
            if self.frames and frame.stamp <= self.frames[-1].stamp:
                return
            if self.frames and frame.stamp - self.frames[-1].stamp > self.max_frame_gap:
                self.report('frame gap: window restarted', warn=True)
                self.frames.clear()
            self.frames.append(frame)

    # ---------- inference ----------

    def tick(self):
        now = self.get_clock().now().nanoseconds
        with self.lock:
            newest = self.frames[-1].stamp if self.frames else self.started
            ready = len(self.frames) == self.frames.maxlen and newest != self.done
            window, odom = list(self.frames), list(self.odom)
        if now - newest > 2e9:
            self.report('no RGB-D frames for 2 s: is the ZED in record mode? check the topics and image_reliability',
                        warn=True)
        if not ready:
            self.waiting_since = None
            return
        # Poses and TF are interpolated at image time, never extrapolated: wait until both reach the newest image.
        waiting = ('odometry' if not odom or odom[-1][0] < newest else
                   'TF' if not self.tf.can_transform(self.base_frame, window[-1].frame_id, Time(nanoseconds=newest))
                   else None)
        if waiting:
            # Also in a replay, where the clock is the bag's and never runs ahead of the images.
            self.waiting_since = self.waiting_since or time.monotonic()
            if time.monotonic() - self.waiting_since > 2.0:
                self.report(f'waiting for {waiting} at the newest image time', warn=True)
            return
        self.waiting_since = None
        if time.monotonic() - self.last_run < self.min_period:
            return
        self.done, self.last_run = newest, time.monotonic()
        try:
            extrinsics = self.extrinsics(window, odom)
        except (TransformException, ValueError) as error:
            self.report(f'window skipped: {error}', warn=True)
            return

        v, w = odom[-1][3], odom[-1][4]
        speed = self.last_speed = geometry.choose_speed(v, self.last_speed, self.stop_speed, self.min_speed,
                                                        self.max_speed)
        turn_rate = abs(w) if self.turn_rate_source == 'odom' else 0.0

        for frame in window:
            if isinstance(frame.points, np.ndarray):
                frame.points = torch.from_numpy(frame.points).to(self.model.device)
        pcloud = geometry.voxelize([f.points for f in window], extrinsics, self.model.bounds)
        colors, Ks, extr = (np.stack([f.color for f in window]), np.stack([f.K for f in window]),
                            np.stack(extrinsics))
        results, times = [], []
        for model in self.models:   # the same window for every model
            started = time.monotonic()
            results.append(model.predict(colors, pcloud, Ks, extr, speed, turn_rate))
            times.append((time.monotonic() - started) * 1000)
        latency = (time.monotonic() - self.last_run) * 1000
        self.publish(window[-1], results)
        age = (self.get_clock().now().nanoseconds - newest) / 1e6
        what = [(f'speed {speed:.2f} m/s (odometry), turn rate {turn_rate:.2f} rad/s' if m.vibration else '(mu, nu) model')
                + f', model {t:.0f} ms' for m, t in zip(self.models, times)]
        prefix = [f'{label}: ' for label in self.labels] if len(self.models) > 1 else ['']
        gpu = (f', gpu mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MB peak'   # PyTorch's own, not the whole GPU
               if self.model.device.type == 'cuda' else '')
        self.report('ok: ' + '; '.join(p + w for p, w in zip(prefix, what))
                    + f'; inference {latency:.0f} ms, map age {age:.0f} ms{gpu}')

    def extrinsics(self, window, odom):
        """Per-frame extrinsics relative to the newest frame, exactly as the converter computes them."""
        for frame in window:
            if frame.cam2base is None:
                transform = self.tf.lookup_transform(self.base_frame, frame.frame_id, Time(nanoseconds=frame.stamp))
                frame.cam2base = geometry.transform_matrix(transform.transform)
        first, last = window[0].stamp - 1_000_000_000, window[-1].stamp + 1_000_000_000
        states = [s for s in odom if first <= s[0] <= last]
        return self.get_extrinsics(
            np.array([f.stamp for f in window]), np.array([s[0] for s in states]),
            np.array([s[1] for s in states]), np.array([s[2] for s in states]),
            [f.cam2base for f in window], self.limits, timestamps_ns=True)

    # ---------- outputs ----------

    def publish(self, frame, results):
        """results: one list of [(label, cost)] per model."""
        stamp = Time(nanoseconds=frame.stamp).to_msg()
        resolution, width, height, origin_x, origin_y = self.layout
        grid = OccupancyGrid()
        grid.header.stamp, grid.header.frame_id = stamp, self.base_frame
        grid.info.map_load_time = stamp
        grid.info.resolution = float(resolution)
        grid.info.width, grid.info.height = width, height
        grid.info.origin.position.x, grid.info.origin.position.y = float(origin_x), float(origin_y)
        grid.info.origin.orientation.w = 1.0
        observed = (geometry.observed_mask(self.model.bounds, frame.K, self.model.input_size, frame.cam2base)
                    if self.mark_unobserved else None)
        for pubs, maps in zip(self.costmap_pubs, results):
            for pub, (_, cost) in zip(pubs, maps):
                grid.data = geometry.to_occupancy(cost, observed).tolist()
                pub.publish(grid)

        if not (self.image_pub.get_subscription_count() or self.jpeg_pub.get_subscription_count()):
            return
        maps = [(f'{label}: {name}' if len(self.models) > 1 else name, cost)
                for label, result in zip(self.labels, results) for name, cost in result]
        image = view.render(frame.rgb, maps, self.model.bounds, self.image_height, observed)
        if self.image_pub.get_subscription_count():
            msg = Image(height=image.shape[0], width=image.shape[1], encoding='rgb8',
                        step=image.shape[1] * 3, data=image.tobytes())
            msg.header = grid.header
            self.image_pub.publish(msg)
        if self.jpeg_pub.get_subscription_count():
            ok, jpeg = cv2.imencode('.jpg', image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                msg = CompressedImage(format='jpeg', data=jpeg.tobytes())
                msg.header = grid.header
                self.jpeg_pub.publish(msg)

    def report(self, text, warn=False):
        self.status_pub.publish(String(data=text))
        if warn:
            self.get_logger().warning(text, throttle_duration_sec=5.0)
        else:
            self.get_logger().info(text, throttle_duration_sec=10.0)


def main(args=None):
    rclpy.init(args=args)
    node = TraversabilityNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl+C reaches the node twice (terminal and launch): the second must not interrupt the cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        executor.shutdown()   # waits for a running inference
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
