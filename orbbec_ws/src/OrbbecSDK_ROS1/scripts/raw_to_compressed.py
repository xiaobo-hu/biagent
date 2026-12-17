#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np

from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge


class RawToCompressedNode:
    def __init__(self):
        self.bridge = CvBridge()

        # params
        self.camera_name = rospy.get_param("~camera_name", "camera_r")

        default_color_in  = f"/{self.camera_name}/color/image_raw"
        default_depth_in  = f"/{self.camera_name}/depth/image_raw"
        default_color_out = f"/{self.camera_name}/color/image_raw/compressed"
        default_depth_out = f"/{self.camera_name}/depth/image_raw/compressed"

        # 仍然允许你“完全自定义 topic”（优先级更高）
        self.color_in  = rospy.get_param("~color_in",  default_color_in)
        self.depth_in  = rospy.get_param("~depth_in",  default_depth_in)
        self.color_out = rospy.get_param("~color_out", default_color_out)
        self.depth_out = rospy.get_param("~depth_out", default_depth_out)


        # JPEG quality: 1~100
        self.jpeg_quality = int(rospy.get_param("~jpeg_quality", 80))
        self.jpeg_quality = max(1, min(100, self.jpeg_quality))

        # PNG compression level: 0~9
        self.png_level = int(rospy.get_param("~png_level", 3))
        self.png_level = max(0, min(9, self.png_level))

        # If True: publish only when someone subscribes to compressed topics
        self.lazy = bool(rospy.get_param("~lazy", False))

        self.pub_color = rospy.Publisher(self.color_out, CompressedImage, queue_size=1)
        self.pub_depth = rospy.Publisher(self.depth_out, CompressedImage, queue_size=1)

        self.sub_color = rospy.Subscriber(self.color_in, Image, self.on_color, queue_size=1, buff_size=2**24)
        self.sub_depth = rospy.Subscriber(self.depth_in, Image, self.on_depth, queue_size=1, buff_size=2**24)

        rospy.loginfo("raw_to_compressed node started.")
        rospy.loginfo("  color: %s -> %s (jpeg q=%d)", self.color_in, self.color_out, self.jpeg_quality)
        rospy.loginfo("  depth: %s -> %s (png level=%d)", self.depth_in, self.depth_out, self.png_level)
        rospy.loginfo("  lazy=%s", self.lazy)

    def _should_publish(self, pub):
        if not self.lazy:
            return True
        return pub.get_num_connections() > 0

    def on_color(self, msg: Image):
        if not self._should_publish(self.pub_color):
            return

        # $ rostopic echo -n 1 /camera_f/color/image_raw | grep encoding
        # encoding: "rgb8"
        # 原始图像是RGB顺序，此处强制转换为BGR顺序
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logwarn_throttle(5.0, "color cv_bridge convert failed: %s", str(e))
            return

        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        ok, enc = cv2.imencode(".jpg", cv_img, params)
        if not ok:
            rospy.logwarn_throttle(5.0, "color imencode jpg failed")
            return

        out = CompressedImage()
        out.header = msg.header
        out.format = "jpeg"
        out.data = np.asarray(enc).tobytes()
        self.pub_color.publish(out)

    def on_depth(self, msg: Image):
        if not self._should_publish(self.pub_depth):
            return

        # 深度一般是 16UC1 / 32FC1。PNG 对 16UC1 友好（保真），JPEG 不适合深度。
        try:
            # 保留原始深度格式，不强制转 8bit
            cv_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:
            rospy.logwarn_throttle(5.0, "depth cv_bridge convert failed: %s", str(e))
            return

        # 如果是 float 深度（32FC1），PNG 也能存，但有些工具链兼容性一般。
        # 这里给个保守策略：32FC1 转为 16UC1（单位：米->毫米）再编码。
        if cv_depth.dtype == np.float32:
            # NaN/inf 处理
            depth_m = cv_depth.copy()
            depth_m[~np.isfinite(depth_m)] = 0.0
            depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
            cv_depth_enc = depth_mm
        elif cv_depth.dtype == np.uint16:
            cv_depth_enc = cv_depth
        else:
            # 其它情况（比如 uint8）也可以直接 png
            cv_depth_enc = cv_depth

        params = [int(cv2.IMWRITE_PNG_COMPRESSION), self.png_level]
        ok, enc = cv2.imencode(".png", cv_depth_enc, params)
        if not ok:
            rospy.logwarn_throttle(5.0, "depth imencode png failed")
            return

        out = CompressedImage()
        out.header = msg.header
        out.format = "png"
        out.data = np.asarray(enc).tobytes()
        self.pub_depth.publish(out)


def main():
    rospy.init_node("raw_to_compressed", anonymous=False)
    RawToCompressedNode()
    rospy.spin()


if __name__ == "__main__":
    main()
