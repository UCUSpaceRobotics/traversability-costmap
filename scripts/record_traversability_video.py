#!/usr/bin/env python3
"""Save the live traversability picture (camera next to the cost map(s)) as a video file.

Reads the JPEG topic the node publishes (default /rover/traversability/image/compressed) and writes an MP4 at a
fixed frame rate in real time: a frame is held until the next map arrives, so a slow model shows as a frozen
picture, not as a sped-up video. Frame times are the header stamps (the camera time of the newest frame of each
window). Also writes <output>.status.txt: every status message of the node (speed, time per model, map age).

Needs ROS 2 (rclpy), OpenCV and numpy. Normally started by `scripts/deploy_traversability.sh video`, which runs it
in the rover container and copies the files to the laptop. Stops after --seconds, or on Ctrl+C.

    python3 record_traversability_video.py --output run.mp4 --seconds 120
"""
import argparse
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String


class Recorder(Node):

    def __init__(self, args):
        super().__init__('traversability_video')
        self.args = args
        self.writer = None
        self.t0 = self.last_t = None        # ns: stamp of the first frame, of the newest frame
        self.written = 0                    # frames in the video
        self.frame = None
        self.received = 0
        self.status = open(args.output + '.status.txt', 'w')
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(CompressedImage, args.topic, self.on_image, qos)
        self.create_subscription(String, args.status_topic, self.on_status, qos)
        self.get_logger().info(f'recording {args.topic} to {args.output} at {args.fps} fps')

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
        seconds = (self.last_t - self.t0) / 1e9 if self.t0 is not None else 0.0
        self.status.write(f'{seconds:8.2f} s  {msg.data}\n')

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.status.close()
        self.get_logger().info(f'{self.received} maps in {self.written} frames '
                               f'({self.written / self.args.fps:.1f} s) saved to {self.args.output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--output', default='traversability.mp4', help='video file (default %(default)s)')
    parser.add_argument('--topic', default='/rover/traversability/image/compressed')
    parser.add_argument('--status-topic', default='/rover/traversability/status')
    parser.add_argument('--fps', type=float, default=10.0, help='frame rate of the video (default %(default)s)')
    parser.add_argument('--seconds', type=float, default=0.0, help='stop after this long (0 = until Ctrl+C)')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = Recorder(args)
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
