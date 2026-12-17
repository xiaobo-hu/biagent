#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np

from sensor_msgs.msg import CompressedImage, Image
from cv_bridge import CvBridge


class CompressedToRawNode:
    def __init__(self):
        self.bridge = CvBridge()

        self.camera_name = rospy.get_param("~camera_name", "camera_r")

        # 默认 topic：与上一版压缩节点匹配
        default_color_in  = f"/{self.camera_name}/color/image_raw/compressed"
        default_depth_in  = f"/{self.camera_name}/depth/image_raw/compressed"
        default_color_out = f"/{self.camera_name}/color/image_raw/uncompressed"
        default_depth_out = f"/{self.camera_name}/depth/image_raw/uncompressed"

        # 允许完全覆盖
        self.color_in  = rospy.get_param("~color_in",  default_color_in)
        self.depth_in  = rospy.get_param("~depth_in",  default_depth_in)
        self.color_out = rospy.get_param("~color_out", default_color_out)
        self.depth_out = rospy.get_param("~depth_out", default_depth_out)

        # lazy: 没人订阅输出时不解码
        self.lazy = bool(rospy.get_param("~lazy", False))

        # 输出编码（你若想改成 rgb8 也行，但 OpenCV 默认是 BGR）
        self.color_encoding = rospy.get_param("~color_encoding", "bgr8")
        # depth 默认按 16UC1 发布（如果解出来是 float32，会按 32FC1 发布）
        self.depth_frame_id_override = rospy.get_param("~depth_frame_id", "")  # 可选覆盖 frame_id
        self.color_frame_id_override = rospy.get_param("~color_frame_id", "")

        self.pub_color = rospy.Publisher(self.color_out, Image, queue_size=1)
        self.pub_depth = rospy.Publisher(self.depth_out, Image, queue_size=1)

        self.sub_color = rospy.Subscriber(self.color_in, CompressedImage, self.on_color, queue_size=1, buff_size=2**24)
        self.sub_depth = rospy.Subscriber(self.depth_in, CompressedImage, self.on_depth, queue_size=1, buff_size=2**24)

        rospy.loginfo("compressed_to_raw node started.")
        rospy.loginfo("  color: %s -> %s", self.color_in, self.color_out)
        rospy.loginfo("  depth: %s -> %s", self.depth_in, self.depth_out)
        rospy.loginfo("  camera_name=%s lazy=%s", self.camera_name, self.lazy)

    def _should_publish(self, pub):
        if not self.lazy:
            return True
        return pub.get_num_connections() > 0

    def on_color(self, msg: CompressedImage):
        if not self._should_publish(self.pub_color):
            return

        # 解 jpeg/png 到 OpenCV Mat（BGR）
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            rospy.logwarn_throttle(5.0, "color imdecode failed (format=%s)", msg.format)
            return

        out = self.bridge.cv2_to_imgmsg(img, encoding=self.color_encoding)
        out.header = msg.header
        if self.color_frame_id_override:
            out.header.frame_id = self.color_frame_id_override

        self.pub_color.publish(out)

    def on_depth(self, msg: CompressedImage):
        if not self._should_publish(self.pub_depth):
            return

        np_arr = np.frombuffer(msg.data, dtype=np.uint8)

        # 深度用 png 解码：尽量保持原始位深（16UC1）
        # IMREAD_UNCHANGED 会保留 uint16
        depth = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        if depth is None:
            rospy.logwarn_throttle(5.0, "depth imdecode failed (format=%s)", msg.format)
            return

        # 生成 Image 消息：根据 dtype 决定 encoding
        if depth.dtype == np.uint16:
            encoding = "16UC1"
        elif depth.dtype == np.float32:
            encoding = "32FC1"
        elif depth.dtype == np.uint8:
            # 极少情况：如果你压缩端发的是 8bit 深度图
            encoding = "mono8"
        else:
            rospy.logwarn_throttle(5.0, "unsupported depth dtype=%s shape=%s", str(depth.dtype), str(depth.shape))
            return

        out = self.bridge.cv2_to_imgmsg(depth, encoding=encoding)
        out.header = msg.header
        if self.depth_frame_id_override:
            out.header.frame_id = self.depth_frame_id_override

        self.pub_depth.publish(out)


def main():
    rospy.init_node("compressed_to_raw", anonymous=False)
    CompressedToRawNode()
    rospy.spin()


if __name__ == "__main__":
    main()
