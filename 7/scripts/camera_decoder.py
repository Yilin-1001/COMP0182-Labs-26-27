#!/usr/bin/env python3
"""Decode a robot's H.264 camera to /<robot>/camera/video_raw, riding over lost packets.

The robot sends H.264 over Wi-Fi best effort, so packets get lost, most of all while the
robot turns: then almost every pixel changes and each frame is several times larger. The
course decoder (packages/camera_decoder) drops its codec at every gap in the packet
sequence and outputs nothing until the next keyframe, so one lost packet blanks the
camera for up to a whole keyframe interval: a sign swept past in that time is never seen.

Here a gap is only counted: the codec carries on and FFmpeg conceals the missing blocks.
Frames until the next keyframe may show smears where the lost data was, but the rest of
the image is sound, and ArUco checks every marker's bits (and the blind search wants
several frames in a row to accept a reading), so a smear cannot pass for a sign. Only a
packet the codec rejects resets it, as before.

The node also republishes the packets on camera/video_relayed for RViz's CameraStream,
and keeps FASTRTPS_DEFAULT_PROFILES_FILE (.env), so it reaches the robot on a network
that blocks DDS multicast. Every 10 s it logs packets, losses and decoded frames.
Publishes no motion.
"""

import argparse
import re
import time


class TolerantDecoder:
    """H.264 packets (FFMPEGPacket) -> [(av.VideoFrame, header)], continuing past gaps."""

    def __init__(self):
        import av

        av.logging.set_level(av.logging.PANIC)  # concealment warnings on every damaged frame
        self.av = av
        self.codec = None
        self.next_pts = None
        self.headers = {}
        self.stats = {"packets": 0, "lost": 0, "gaps": 0, "keyframes": 0, "resets": 0,
                      "frames": 0, "damaged": 0}
        self.damaged = False  # a packet was lost since the last keyframe

    def reset(self):
        self.codec = None
        self.headers.clear()
        self.stats["resets"] += 1

    def decode(self, message):
        if message.encoding.partition(";")[0] != "h264" or message.pts >= 2**63:
            return []
        s = self.stats
        s["packets"] += 1
        keyframe = bool(message.flags & 1)
        s["keyframes"] += keyframe
        if self.next_pts is not None and message.pts != self.next_pts:
            if message.pts > self.next_pts and message.pts - self.next_pts < 10_000:
                s["lost"] += message.pts - self.next_pts
                s["gaps"] += 1
                self.damaged = True
            else:  # the encoder restarted (robot camera restarted): start clean
                self.reset()
        self.next_pts = message.pts + 1
        if keyframe:
            self.damaged = False

        if self.codec is None:
            if not keyframe:
                return []
            self.codec = self.av.CodecContext.create("h264", "r")
            self.codec.thread_count = 1

        packet = self.av.Packet(bytes(message.data))
        packet.pts = message.pts
        self.headers[message.pts] = message.header
        if len(self.headers) > 32:  # bound metadata even when damaged packets yield no frames
            del self.headers[next(iter(self.headers))]
        try:
            frames = self.codec.decode(packet)
        except self.av.error.InvalidDataError:
            self.reset()
            return []

        decoded = []
        for frame in frames:
            header = self.headers.pop(frame.pts, None)
            if header is not None:
                decoded.append((frame, header))
        s["frames"] += len(decoded)
        s["damaged"] += len(decoded) if self.damaged else 0
        return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot-name", required=True)
    parser.add_argument("--input-topic", default="camera/video_encoded")
    parser.add_argument("--output-topic", default="camera/video_raw")
    parser.add_argument("--relay-topic", default="camera/video_relayed",
                        help="republish the packets here for RViz ('' to stop)")
    parser.add_argument("--stats-period", type=float, default=10.0)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.robot_name):
        parser.error("robot-name must be the robot name without a leading slash")

    import rclpy
    from cv_bridge import CvBridge
    from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image

    rclpy.init()
    node = rclpy.create_node("camera_decoder", namespace=f"/{args.robot_name}")
    log = node.get_logger()
    decoder, bridge = TolerantDecoder(), CvBridge()
    publisher = node.create_publisher(Image, args.output_topic, 1)
    relay = (node.create_publisher(FFMPEGPacket, args.relay_topic,
                                   QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
             if args.relay_topic else None)
    last = {"time": time.monotonic(), **decoder.stats}

    def receive(message):
        if relay is not None:
            relay.publish(message)
        for frame, header in decoder.decode(message):
            image = bridge.cv2_to_imgmsg(frame.to_ndarray(format="bgr24"), encoding="bgr8")
            image.header = header
            publisher.publish(image)
        if decoder.stats["packets"] == 1:
            log.info(f"Camera packets arriving; decoding to {publisher.topic_name}")

    def report():
        now, s = time.monotonic(), decoder.stats
        dt = max(now - last["time"], 1e-3)
        d = {k: s[k] - last[k] for k in s}
        if d["packets"] or s["packets"]:
            sent = d["packets"] + d["lost"]
            log.info(f"last {dt:.0f} s: {d['packets'] / dt:.1f} packets/s, lost {d['lost']}"
                     f" ({100 * d['lost'] / max(sent, 1):.0f}%, {d['gaps']} gaps),"
                     f" {d['frames'] / dt:.1f} frames/s ({d['damaged']} after a loss),"
                     f" {d['keyframes']} keyframes, {d['resets']} resets")
        last.update(time=now, **s)

    # deeper than the course decoder's 5: decoding a large frame must not drop the next packets
    subscription = node.create_subscription(
        FFMPEGPacket, args.input_topic, receive,
        QoSProfile(depth=30, reliability=ReliabilityPolicy.BEST_EFFORT))
    if args.stats_period > 0:
        node.create_timer(args.stats_period, report)
    log.info(f"Waiting for {subscription.topic_name}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
