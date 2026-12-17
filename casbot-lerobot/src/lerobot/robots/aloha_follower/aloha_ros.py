import numpy as np
from collections import deque
import rospy
from std_msgs.msg import Header
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Image
from nav_msgs.msg import Odometry
from lerobot.robots.utils import NumpyBridge
import time
import threading
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class RosConfig:    
    # ROS topics - Images
    img_front_topic: str = '/camera_f/color/image_raw'
    img_left_topic: str = '/camera_l/color/image_raw'
    img_right_topic: str = '/camera_r/color/image_raw'
    
    # ROS topics - Depth images
    img_front_depth_topic: str = '/camera_f/depth/image_raw'
    img_left_depth_topic: str = '/camera_l/depth/image_raw'
    img_right_depth_topic: str = '/camera_r/depth/image_raw'
    
    # ROS topics - Puppet arms
    puppet_arm_left_cmd_topic: str = '/master/joint_left'
    puppet_arm_right_cmd_topic: str = '/master/joint_right'
    puppet_arm_left_topic: str = '/puppet/joint_left'
    puppet_arm_right_topic: str = '/puppet/joint_right'
    
    # ROS topics - Robot base
    robot_base_topic: str = '/odom_raw'
    robot_base_cmd_topic: str = '/cmd_vel'
    use_robot_base: bool = False
    
    # Control parameters
    publish_rate: int = 40
    arm_steps_length: tuple[float, ...] = (0.002, 0.002, 0.002, 0.002, 0.002, 0.002, 0.2)
    use_depth_image: bool = False


class RosOperator:
    """
    Sub: subscribe state data and store in deque, use get_frame() to obtain the state at frame_time
    TODO: interpolation of joint angles maybe not appropriate.
    """
    def __init__(self):        
        self.robot_base_deque = None
        self.puppet_arm_right_deque = None
        self.puppet_arm_left_deque = None
        self.img_front_deque = None
        self.img_right_deque = None
        self.img_left_deque = None
        self.img_front_depth_deque = None
        self.img_right_depth_deque = None
        self.img_left_depth_deque = None
        self.bridge = None
        self.puppet_arm_left_publisher = None
        self.puppet_arm_right_publisher = None
        self.robot_base_publisher = None
        self.puppet_arm_publish_thread = None
        self.puppet_arm_publish_lock = None
        self.args = RosConfig()
        self.ctrl_state = False
        self.ctrl_state_lock = threading.Lock()
        self.init()
        self.init_ros()
        self.init_robot()

    def is_ros_running(self) -> bool:
        """Check if ROS node is still active.
        
        Returns:
            bool: True if ROS is running, False if shutdown (e.g., after Ctrl+C)
        """
        try:
            return not rospy.is_shutdown()
        except Exception:
            return False

    def init_robot(self):
        # initial pose, set the last value as 3.557830810546875 to open grippers. The joint range for gripper is [0, 0.357].
        left0 = [-0.00133514404296875, 0.00209808349609375, 0.01583099365234375, -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, 3.557830810546875]
        right0 = [-0.00133514404296875, 0.00438690185546875, 0.034523963928222656, -0.053597450256347656, -0.00476837158203125, -0.00209808349609375, 3.557830810546875]
        left1 = [-0.00133514404296875, 0.00209808349609375, 0.01583099365234375, -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, 0.0]
        right1 = [-0.00133514404296875, 0.00438690185546875, 0.034523963928222656, -0.053597450256347656, -0.00476837158203125, -0.00209808349609375, 0.0]
        
        self.puppet_arm_publish_continuous(left0, right0)
        time.sleep(0.5)
        self.puppet_arm_publish_continuous(left1, right1)

    def init(self):
        self.bridge = NumpyBridge()
        self.img_left_deque = deque()
        self.img_right_deque = deque()
        self.img_front_deque = deque()
        self.img_left_depth_deque = deque()
        self.img_right_depth_deque = deque()
        self.img_front_depth_deque = deque()
        self.puppet_arm_left_deque = deque()
        self.puppet_arm_right_deque = deque()
        self.robot_base_deque = deque()
        self.puppet_arm_publish_lock = threading.Lock()
        self.puppet_arm_publish_lock.acquire()

    def puppet_arm_publish(self, left, right):
        joint_state_msg = JointState()
        joint_state_msg.header = Header()
        joint_state_msg.header.stamp = rospy.Time.now()  # 设置时间戳
        joint_state_msg.name = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']  # 设置关节名称
        joint_state_msg.position = left
        self.puppet_arm_left_publisher.publish(joint_state_msg)
        joint_state_msg.position = right
        self.puppet_arm_right_publisher.publish(joint_state_msg)

    def robot_base_publish(self, vel):
        vel_msg = Twist()
        vel_msg.linear.x = vel[0]
        vel_msg.linear.y = 0
        vel_msg.linear.z = 0
        vel_msg.angular.x = 0
        vel_msg.angular.y = 0
        vel_msg.angular.z = vel[1]
        self.robot_base_publisher.publish(vel_msg)

    def puppet_arm_publish_continuous(self, left, right, arm_steps_length: tuple[float, ...] | None = None):
        """
        Limit the joint change with in the range of args.arm_steps_length
        """
        if arm_steps_length is None:
            arm_steps_length = self.args.arm_steps_length
        rate = rospy.Rate(3*self.args.publish_rate) # larger publish_rate for interpolation
        left_arm = None
        right_arm = None
        while True and not rospy.is_shutdown():
            if len(self.puppet_arm_left_deque) != 0:
                left_arm = list(self.puppet_arm_left_deque[-1].position)
                left_arm[-1] = left_arm[-1]*12 #HACK: for gripper, the command (master) is 12 times the state (puppet)
            if len(self.puppet_arm_right_deque) != 0:
                right_arm = list(self.puppet_arm_right_deque[-1].position)
                right_arm[-1] = right_arm[-1]*12 #HACK: for gripper, the command (master) is 12 times the state (puppet)
            if left_arm is None or right_arm is None:
                rate.sleep()
                continue
            else:
                break
        print(f"right: {right[1]}, right_arm: {right_arm[1]}")
        left_symbol = [1 if left[i] - left_arm[i] > 0 else -1 for i in range(len(left))]
        right_symbol = [1 if right[i] - right_arm[i] > 0 else -1 for i in range(len(right))]
        flag = True
        step = 0
        while flag and not rospy.is_shutdown():
            if self.puppet_arm_publish_lock.acquire(False):
                return
            left_diff = [abs(left[i] - left_arm[i]) for i in range(len(left))]
            right_diff = [abs(right[i] - right_arm[i]) for i in range(len(right))]
            flag = False
            for i in range(len(left)):
                if left_diff[i] < arm_steps_length[i]:# FIXME: inconsistent change between joints
                    left_arm[i] = left[i]
                else:
                    left_arm[i] += left_symbol[i] * arm_steps_length[i] # limit the max joint change
                    flag = True
            for i in range(len(right)):
                if right_diff[i] < arm_steps_length[i]:
                    right_arm[i] = right[i]
                else:
                    right_arm[i] += right_symbol[i] * arm_steps_length[i]
                    flag = True
            joint_state_msg = JointState()
            joint_state_msg.header = Header()
            joint_state_msg.header.stamp = rospy.Time.now()  # 设置时间戳
            joint_state_msg.name = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']  # 设置关节名称
            joint_state_msg.position = left_arm
            self.puppet_arm_left_publisher.publish(joint_state_msg)
            joint_state_msg.position = right_arm
            self.puppet_arm_right_publisher.publish(joint_state_msg)
            step += 1
            # logger.info(f"puppet_arm_publish_continuous: {step}, left_arm: {np.array(left_arm)}, right_arm: {np.array(right_arm)}")
            rate.sleep()

    def puppet_arm_publish_linear(self, left, right):
        """
        Linear interpolation between current state and next inferred state
        """
        num_step = 300
        rate = rospy.Rate(200)

        left_arm = None
        right_arm = None

        while True and not rospy.is_shutdown():
            if len(self.puppet_arm_left_deque) != 0:
                left_arm = list(self.puppet_arm_left_deque[-1].position)
                left_arm[-1] = left_arm[-1]*12 #HACK: for gripper, the command (master) is 12 times the state (puppet)
            if len(self.puppet_arm_right_deque) != 0:
                right_arm = list(self.puppet_arm_right_deque[-1].position)
                right_arm[-1] = right_arm[-1]*12 #HACK: for gripper, the command (master) is 12 times the state (puppet)
            if left_arm is None or right_arm is None:
                rate.sleep()
                continue
            else:
                break

        traj_left_list = np.linspace(left_arm, left, num_step) # FIXME: inconsistent change between joints
        traj_right_list = np.linspace(right_arm, right, num_step)

        for i in range(len(traj_left_list)):
            traj_left = traj_left_list[i]
            traj_right = traj_right_list[i]
            traj_left[-1] = left[-1]
            traj_right[-1] = right[-1]
            joint_state_msg = JointState()
            joint_state_msg.header = Header()
            joint_state_msg.header.stamp = rospy.Time.now()  # 设置时间戳
            joint_state_msg.name = ['joint0', 'joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']  # 设置关节名称
            joint_state_msg.position = traj_left
            self.puppet_arm_left_publisher.publish(joint_state_msg)
            joint_state_msg.position = traj_right
            self.puppet_arm_right_publisher.publish(joint_state_msg)
            rate.sleep()

    def puppet_arm_publish_continuous_thread(self, left, right):
        if self.puppet_arm_publish_thread is not None:
            self.puppet_arm_publish_lock.release()
            self.puppet_arm_publish_thread.join()
            self.puppet_arm_publish_lock.acquire(False)
            self.puppet_arm_publish_thread = None
        self.puppet_arm_publish_thread = threading.Thread(target=self.puppet_arm_publish_continuous, args=(left, right))
        self.puppet_arm_publish_thread.start()

    def get_frame(self):
        # Check if any required deque is empty
        if len(self.img_left_deque) == 0:
            logger.warning("img_left_deque is empty")
            return False, None
        if len(self.img_right_deque) == 0:
            logger.warning("img_right_deque is empty")
            return False, None
        if len(self.img_front_deque) == 0:
            logger.warning("img_front_deque is empty")
            return False, None
        if self.args.use_depth_image:
            if len(self.img_left_depth_deque) == 0:
                logger.warning("img_left_depth_deque is empty")
                return False, None
            if len(self.img_right_depth_deque) == 0:
                logger.warning("img_right_depth_deque is empty")
                return False, None
            if len(self.img_front_depth_deque) == 0:
                logger.warning("img_front_depth_deque is empty")
                return False, None
        
        # Calculate frame_time
        if self.args.use_depth_image:
            frame_time = min([self.img_left_deque[-1].header.stamp.to_sec(), self.img_right_deque[-1].header.stamp.to_sec(), self.img_front_deque[-1].header.stamp.to_sec(),
                              self.img_left_depth_deque[-1].header.stamp.to_sec(), self.img_right_depth_deque[-1].header.stamp.to_sec(), self.img_front_depth_deque[-1].header.stamp.to_sec()])
        else:
            frame_time = min([self.img_left_deque[-1].header.stamp.to_sec(), self.img_right_deque[-1].header.stamp.to_sec(), self.img_front_deque[-1].header.stamp.to_sec()])

        # Check if all data is synchronized to frame_time
        if len(self.img_left_deque) == 0 or self.img_left_deque[-1].header.stamp.to_sec() < frame_time:
            logger.warning(f"img_left timestamp ({self.img_left_deque[-1].header.stamp.to_sec() if len(self.img_left_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if len(self.img_right_deque) == 0 or self.img_right_deque[-1].header.stamp.to_sec() < frame_time:
            logger.warning(f"img_right timestamp ({self.img_right_deque[-1].header.stamp.to_sec() if len(self.img_right_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if len(self.img_front_deque) == 0 or self.img_front_deque[-1].header.stamp.to_sec() < frame_time:
            logger.warning(f"img_front timestamp ({self.img_front_deque[-1].header.stamp.to_sec() if len(self.img_front_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if len(self.puppet_arm_left_deque) == 0 or self.puppet_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            logger.warning(f"puppet_arm_left timestamp ({self.puppet_arm_left_deque[-1].header.stamp.to_sec() if len(self.puppet_arm_left_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if len(self.puppet_arm_right_deque) == 0 or self.puppet_arm_right_deque[-1].header.stamp.to_sec() < frame_time:
            logger.warning(f"puppet_arm_right timestamp ({self.puppet_arm_right_deque[-1].header.stamp.to_sec() if len(self.puppet_arm_right_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if self.args.use_depth_image and (len(self.img_left_depth_deque) == 0 or self.img_left_depth_deque[-1].header.stamp.to_sec() < frame_time):
            logger.warning(f"img_left_depth timestamp ({self.img_left_depth_deque[-1].header.stamp.to_sec() if len(self.img_left_depth_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if self.args.use_depth_image and (len(self.img_right_depth_deque) == 0 or self.img_right_depth_deque[-1].header.stamp.to_sec() < frame_time):
            logger.warning(f"img_right_depth timestamp ({self.img_right_depth_deque[-1].header.stamp.to_sec() if len(self.img_right_depth_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if self.args.use_depth_image and (len(self.img_front_depth_deque) == 0 or self.img_front_depth_deque[-1].header.stamp.to_sec() < frame_time):
            logger.warning(f"img_front_depth timestamp ({self.img_front_depth_deque[-1].header.stamp.to_sec() if len(self.img_front_depth_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None
        if self.args.use_robot_base and (len(self.robot_base_deque) == 0 or self.robot_base_deque[-1].header.stamp.to_sec() < frame_time):
            logger.warning(f"robot_base timestamp ({self.robot_base_deque[-1].header.stamp.to_sec() if len(self.robot_base_deque) > 0 else 'N/A'}) < frame_time ({frame_time})")
            return False, None

        while self.img_left_deque[0].header.stamp.to_sec() < frame_time: # obtain data at frame_time
            self.img_left_deque.popleft()
        img_left = self.bridge.imgmsg_to_cv2(self.img_left_deque.popleft(), 'passthrough')

        while self.img_right_deque[0].header.stamp.to_sec() < frame_time:
            self.img_right_deque.popleft()
        img_right = self.bridge.imgmsg_to_cv2(self.img_right_deque.popleft(), 'passthrough')

        while self.img_front_deque[0].header.stamp.to_sec() < frame_time:
            self.img_front_deque.popleft()
        img_front = self.bridge.imgmsg_to_cv2(self.img_front_deque.popleft(), 'passthrough')

        while self.puppet_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_left_deque.popleft()
        puppet_arm_left = self.puppet_arm_left_deque.popleft()

        while self.puppet_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_right_deque.popleft()
        puppet_arm_right = self.puppet_arm_right_deque.popleft()

        img_left_depth = None
        if self.args.use_depth_image:
            while self.img_left_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_left_depth_deque.popleft()
            img_left_depth = self.bridge.imgmsg_to_cv2(self.img_left_depth_deque.popleft(), 'passthrough')

        img_right_depth = None
        if self.args.use_depth_image:
            while self.img_right_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_right_depth_deque.popleft()
            img_right_depth = self.bridge.imgmsg_to_cv2(self.img_right_depth_deque.popleft(), 'passthrough')

        img_front_depth = None
        if self.args.use_depth_image:
            while self.img_front_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_front_depth_deque.popleft()
            img_front_depth = self.bridge.imgmsg_to_cv2(self.img_front_depth_deque.popleft(), 'passthrough')

        robot_base = None
        if self.args.use_robot_base:
            while self.robot_base_deque[0].header.stamp.to_sec() < frame_time:
                self.robot_base_deque.popleft()
            robot_base = self.robot_base_deque.popleft()

        return True, (img_front, img_left, img_right, img_front_depth, img_left_depth, img_right_depth,
                puppet_arm_left, puppet_arm_right, robot_base)

    def img_left_callback(self, msg):
        if len(self.img_left_deque) >= 2000:
            self.img_left_deque.popleft()
        self.img_left_deque.append(msg)

    def img_right_callback(self, msg):
        if len(self.img_right_deque) >= 2000:
            self.img_right_deque.popleft()
        self.img_right_deque.append(msg)

    def img_front_callback(self, msg):
        if len(self.img_front_deque) >= 2000:
            self.img_front_deque.popleft()
        self.img_front_deque.append(msg)

    def img_left_depth_callback(self, msg):
        if len(self.img_left_depth_deque) >= 2000:
            self.img_left_depth_deque.popleft()
        self.img_left_depth_deque.append(msg)

    def img_right_depth_callback(self, msg):
        if len(self.img_right_depth_deque) >= 2000:
            self.img_right_depth_deque.popleft()
        self.img_right_depth_deque.append(msg)

    def img_front_depth_callback(self, msg):
        if len(self.img_front_depth_deque) >= 2000:
            self.img_front_depth_deque.popleft()
        self.img_front_depth_deque.append(msg)

    def puppet_arm_left_callback(self, msg):
        if len(self.puppet_arm_left_deque) >= 2000:
            self.puppet_arm_left_deque.popleft()
        self.puppet_arm_left_deque.append(msg)

    def puppet_arm_right_callback(self, msg):
        if len(self.puppet_arm_right_deque) >= 2000:
            self.puppet_arm_right_deque.popleft()
        self.puppet_arm_right_deque.append(msg)

    def robot_base_callback(self, msg):
        if len(self.robot_base_deque) >= 2000:
            self.robot_base_deque.popleft()
        self.robot_base_deque.append(msg)

    def ctrl_callback(self, msg):
        self.ctrl_state_lock.acquire()
        self.ctrl_state = msg.data
        self.ctrl_state_lock.release()

    def get_ctrl_state(self):
        self.ctrl_state_lock.acquire()
        state = self.ctrl_state
        self.ctrl_state_lock.release()
        return state

    def init_ros(self):
        # Check if ROS node is already initialized (e.g., by a parent ROS node wrapper)
        # This allows RosOperator to work both standalone and within a ROS node
        try:
            if not rospy.core.is_initialized():
                rospy.init_node('aloha_ros_operator', anonymous=True)
                rospy.loginfo("RosOperator: Initialized new ROS node 'joint_state_publisher'")
            else:
                rospy.loginfo("RosOperator: Reusing existing ROS node (already initialized)")
        except Exception as e:
            rospy.logwarn(f"RosOperator: ROS init exception (likely already initialized): {e}")
        
        rospy.Subscriber(self.args.img_left_topic, Image, self.img_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_right_topic, Image, self.img_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_front_topic, Image, self.img_front_callback, queue_size=1000, tcp_nodelay=True)
        if self.args.use_depth_image:
            rospy.Subscriber(self.args.img_left_depth_topic, Image, self.img_left_depth_callback, queue_size=1000, tcp_nodelay=True)
            rospy.Subscriber(self.args.img_right_depth_topic, Image, self.img_right_depth_callback, queue_size=1000, tcp_nodelay=True)
            rospy.Subscriber(self.args.img_front_depth_topic, Image, self.img_front_depth_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_left_topic, JointState, self.puppet_arm_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_right_topic, JointState, self.puppet_arm_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.robot_base_topic, Odometry, self.robot_base_callback, queue_size=1000, tcp_nodelay=True)
        self.puppet_arm_left_publisher = rospy.Publisher(self.args.puppet_arm_left_cmd_topic, JointState, queue_size=10)
        self.puppet_arm_right_publisher = rospy.Publisher(self.args.puppet_arm_right_cmd_topic, JointState, queue_size=10)
        self.robot_base_publisher = rospy.Publisher(self.args.robot_base_cmd_topic, Twist, queue_size=10)

def main():
    ros_operator = RosOperator()


if __name__ == '__main__':
    main()