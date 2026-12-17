"""
Test functions for ROS2 Robot Operator

This module contains test functions to verify:
- Camera framerate measurement
- State reception
- Command sending functionality
"""

import time
from pathlib import Path

import rclpy
from sensor_msgs.msg import JointState

from lerobot.robots.casbot_follower.casbot_ros2 import (
    Ros2RobotOperator,
    Ros2RobotConfig,
    ROS2CameraConfig,
    StateCommandConfig,
)


def test_receive_state():
    """
    test node - measure actual camera output framerate
    
    strategy:
    - No active loop frequency control (no sleep)
    - Use latest(only_new=True) to only get new frames
    - Count number of new frames obtained per unit time
    - This directly reflects the actual framerate and system processing capacity
    """
    rclpy.init()
    
    cameras = {
        "camera_chest": ROS2CameraConfig(
            rgb_topic="/camera_chest/color/image_raw_mini/compressed",
            rgb_msg_module="sensor_msgs.msg",
            rgb_msg_name="CompressedImage"
        ),
        "camera_armleft": ROS2CameraConfig(
            rgb_topic="/camera_armleft/color/image_raw_mini/compressed",
            rgb_msg_module="sensor_msgs.msg",
            rgb_msg_name="CompressedImage"
        ),
        "camera_armright": ROS2CameraConfig(
            rgb_topic="/camera_armright/color/image_raw_mini/compressed",
            rgb_msg_module="sensor_msgs.msg",
            rgb_msg_name="CompressedImage"
        ),
    }
    
    modules = {
        "robot": StateCommandConfig(
            state_topic="/motion_unified/get/joint_state",
            command_topic="/motion_unified/control/Movej_transparent",
        )
    }
    
    config = Ros2RobotConfig.create_modular_config(cameras, modules)
    operator = Ros2RobotOperator(config)
    logger = operator.get_logger()
    
    logger.info("\nWaiting for data...")
    logger.info("Checking topics:")
    logger.info("  Cameras:")
    for name in cameras.keys():
        logger.info(f"    - {cameras[name].rgb_topic}")
    logger.info("  Robot:")
    logger.info(f"    - {modules['robot'].state_topic}")
    
    logger.info("\ntest strategy: Infinite speed loop, count new frame acquisition frequency")
    logger.info("tip: Use 'ros2 topic list' and 'ros2 topic hz <topic>' to check topics")
    logger.info("Press Ctrl+C to stop\n")
    
    frame_count = 0
    total_attempts = 0
    
    # statistics variables - start timing after getting first frame
    test_start_time = None
    last_stats_time = None
    stats_interval = 2.0  # print statistics every 2 seconds
    interval_new_frames = 0
    interval_total_attempts = 0
    
    try:
        while rclpy.ok():
            total_attempts += 1
            interval_total_attempts += 1
            
            result = operator.get_frame()
            
            if result[0]:  # successfully got new frame
                success, (images, depth_images, module_states) = result
                frame_count += 1
                interval_new_frames += 1
                
                # Start timing when first frame is obtained
                if frame_count == 1:
                    test_start_time = time.perf_counter()
                    last_stats_time = test_start_time
                    # reset counter, only count data from first frame
                    total_attempts = 1
                    interval_total_attempts = 1
                    logger.info("\n[START TIMING] Got first frame, start counting\n")
                
                if frame_count % 10 == 0:
                    logger.info(f"[Frame {frame_count}] Got new frame")
                    logger.info(f"  Cameras: {list(images.keys())}")
                    robot_state = module_states.get("robot")
                    if robot_state:
                        logger.info(f"  number of joints: {len(robot_state.position)}")
            else:
                # No new frame available (might be duplicate frame or data not ready)
                if frame_count == 0:
                    print(".", end="", flush=True)  # Keep dot indicator, logger not suitable for no-newline output
            
            # periodically print statistics (only after timing starts)
            if test_start_time is not None:
                now = time.perf_counter()
                if now - last_stats_time >= stats_interval:
                    elapsed = now - last_stats_time
                    new_frame_hz = interval_new_frames / elapsed if elapsed > 0 else 0
                    loop_hz = interval_total_attempts / elapsed if elapsed > 0 else 0
                    
                    logger.info(f"\n[STATS] Past {elapsed:.1f}s:")
                    logger.info(f"  Loop frequency: {loop_hz:.1f} Hz ({interval_total_attempts} attempts)")
                    logger.info(f"  New frames obtained: {interval_new_frames} frames ({new_frame_hz:.1f} Hz)")
                    logger.info(f"  Actual camera framerate: ~{new_frame_hz:.1f} Hz")
                    logger.info(f"  total: new framess={frame_count}, total attempts={total_attempts}\n")
                    
                    # reset statistics
                    last_stats_time = now
                    interval_new_frames = 0
                    interval_total_attempts = 0
            
            # No sleep, loop at maximum speed
    except KeyboardInterrupt:
        print("\n\nStopping...")  # Use print to avoid context invalidation
        
        # print final statistics (only after timing starts)
        if test_start_time is not None and total_attempts > 0:
            total_time = time.perf_counter() - test_start_time
            avg_new_frame_hz = frame_count / total_time
            avg_loop_hz = total_attempts / total_time
            
            print("\n" + "="*60)
            print("Final statistics:")
            print("="*60)
            print(f"  total runtime: {total_time:.1f}s (from first frame)")
            print(f"  total loop count: {total_attempts} ({avg_loop_hz:.1f} Hz)")
            print(f"  New frames obtained: {frame_count} ({avg_new_frame_hz:.1f} Hz)")
            print(f"  Actual camera framerate: ~{avg_new_frame_hz:.1f} Hz")
            print(f"  Average loop count per frame: {total_attempts/frame_count if frame_count > 0 else 0:.1f}")
            print("="*60 + "\n")
        elif frame_count == 0:
            print("\nNo frame data obtained\n")
    finally:
        operator.close()
        try:
            rclpy.shutdown()
        except Exception:
            pass  # ignore duplicate shutdown errors


def test_send_command():
    """
    test command sending functionality
    
    test content:
    - Send JointState command
    - verify command publishing frequency
    - test continuous command sending
    """
    rclpy.init()
    
    cameras = {
        "camera_chest": ROS2CameraConfig(
            rgb_topic="/camera_chest/color/image_raw_mini/compressed",
            rgb_msg_module="sensor_msgs.msg",
            rgb_msg_name="CompressedImage"
        ),
        "camera_armleft": ROS2CameraConfig(
            rgb_topic="/camera_armleft/color/image_raw_mini/compressed",
            rgb_msg_module="sensor_msgs.msg",
            rgb_msg_name="CompressedImage"
        ),
        "camera_armright": ROS2CameraConfig(
            rgb_topic="/camera_armright/color/image_raw_mini/compressed",
            rgb_msg_module="sensor_msgs.msg",
            rgb_msg_name="CompressedImage"
        ),
    }
    
    modules = {
        "robot": StateCommandConfig(
            state_topic="/motion_unified/get/joint_state",
            command_topic="/motion_unified/control/Movej_transparent",
        )
    }
    
    config = Ros2RobotConfig.create_modular_config(cameras, modules)
    operator = Ros2RobotOperator(config)
    logger = operator.get_logger()
    
    logger.info("\n=== Command Sending test ===")
    logger.info("Waiting for initial state...")
    
    # wait to get initial state
    initial_state = None
    for _ in range(100):
        result = operator.get_frame()
        if result[0]:
            success, (images, depth_images, module_states) = result
            initial_state = module_states.get("robot")
            if initial_state:
                logger.info(f"Got initial state: {len(initial_state.position)} joints")
                logger.info(f"Joint names: {initial_state.name}...")
                logger.info(f"Initial position: {[f'{p:.3f}' for p in initial_state.position]}")
                break
        time.sleep(0.1)
    
    if initial_state is None:
        logger.error("Cannot get initial state, exit test")
        operator.close()
        try:
            rclpy.shutdown()
        except Exception:
            pass
        return
    
    logger.info("\ntest 1: Send current state as command (should stay still)")
    logger.info("Send 10 commands, 100ms interval...")
    
    cmd = JointState()
    cmd.name = list(initial_state.name)
    cmd.position = list(initial_state.position)
    
    for i in range(10):
        operator.send_command("robot", cmd)
        logger.info(f"  [{i+1}/10] Sending command")
        time.sleep(0.1)
    
    logger.info("✓ test 1 completed")
    
    logger.info("\nTest 2: High frequency command sending (test publishing performance)")
    logger.info("Send 100 commands at 50Hz...")
    
    start_time = time.perf_counter()
    for i in range(100):
        operator.send_command("robot", cmd)
    elapsed = time.perf_counter() - start_time
    actual_hz = 100 / elapsed
    
    logger.info(f"✓ test 2 completed: Sent 100 commands in{elapsed:.3f}s, Actual frequency{actual_hz:.1f}Hz")
    
    logger.info("\ntest 3: Continuous motion commands (50Hz)")
    input("tip: Robot joints will increment continuously, press Enter to start...")
    logger.info("Send continuously incrementing position commands at 50Hz...")
    
    # configuration parameter: list of joint indices to control
    joint_indices = [6]  # Can be modified to [0, 1, 2] etc. to control multiple joints
    step_size = 0.01  # Increment per frame (radians)
    
    # Initialize current positions
    current_positions = list(initial_state.position)
    
    # Record start position for each controlled joint
    start_positions = {}
    for idx in joint_indices:
        if idx < len(current_positions):
            start_positions[idx] = current_positions[idx]
        else:
            logger.warning(f"Joint index {idx} out of range (total {len(current_positions)} joints）")
            joint_indices = [i for i in joint_indices if i < len(current_positions)]
    
    if not joint_indices:
        logger.error("No valid joint indices, skip test 3")
    else:
        # print start information
        logger.info(f"Controlled joints: {joint_indices}")
        for idx in joint_indices:
            logger.info(f"  Joint[{idx}] start position: {start_positions[idx]:.6f}")
        logger.info(f"Increment per frame: {step_size:.6f}radians ({step_size*180/3.14159:.2f}degrees)")
        logger.info("Start continuous motion (1 second duration)...")
        
        # Send commands 50 times at 50Hz (1 second)
        num_commands = 125
        hz = 30
        period = 1.0 / hz  # 0.02 seconds
        
        start_time = time.perf_counter()
        for i in range(num_commands):
            start_time = time.perf_counter()
            # increment each specified joint
            for idx in joint_indices:
                current_positions[idx] += step_size
            
            # Create and send command
            modified_cmd = JointState()
            modified_cmd.name = list(initial_state.name)
            modified_cmd.position = list(current_positions)
            
            operator.send_command("robot", modified_cmd)
            
            # Print progress every 10 times
            if (i + 1) % 10 == 0:
                progress_info = ", ".join([f"Joint[{idx}]={current_positions[idx]:.6f}" for idx in joint_indices])
                logger.info(f"  [{i+1}/{num_commands}] {progress_info}")
            
            end_time = time.perf_counter()
            elapsed = end_time - start_time
            sleep_time = period - elapsed
            print(f"  [{i+1}/{num_commands}] Sending commandTime elapsed elapsed: {elapsed:.3f}s, sleep_time: {sleep_time:.3f}s", flush=True)
            if sleep_time > 0:
                time.sleep(sleep_time)
        
        elapsed = time.perf_counter() - start_time
        actual_hz = num_commands / elapsed
        
        # Calculate motion for each joint
        logger.info(f"✓ test 3 completed:")
        logger.info(f"  Time elapsed elapsed: {elapsed:.3f}s, Actual frequency: {actual_hz:.1f}Hz")
        for idx in joint_indices:
            end_position = current_positions[idx]
            total_movement = end_position - start_positions[idx]
            logger.info(f"  Joint[{idx}]:")
            logger.info(f"    start position: {start_positions[idx]:.6f}")
            logger.info(f"    End position: {end_position:.6f}")
            logger.info(f"    total movement: {total_movement:.6f}radians ({total_movement*180/3.14159:.2f}degrees)")
    
    logger.info("\n=== All Tests Completed ===")
    logger.info("tip: Use 'ros2 topic echo /motion_unified/control/Movej_transparent' to view sent commands")
    
    try:
        operator.close()
        try:
            rclpy.shutdown()
        except Exception:
            pass
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    # Uncomment the test you want to run:
    test_send_command()
    # test_receive_state()
