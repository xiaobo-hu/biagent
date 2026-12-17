#!/bin/bash

# Source ROS and conda directly (bashrc has early return for non-interactive shells)
source /opt/ros/noetic/setup.bash
source /home/aloha/Documents/orbbec_ws/devel/setup.bash
if [ -f "/home/aloha/miniconda3/etc/profile.d/conda.sh" ]; then
    source /home/aloha/miniconda3/etc/profile.d/conda.sh
fi

set -e  # Exit on error

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Log function
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Global flag to control cleanup
SHOULD_CLEANUP=true
REUSE_EXISTING_HARDWARE="${ALOHA_REUSE_EXISTING_HARDWARE:-0}"

# Cleanup function
cleanup() {
    if [ "$SHOULD_CLEANUP" = false ]; then
        return
    fi
    
    log_warn "Cleaning up processes..."
    
    # Reset robot arms to safe position before shutdown
    log_info "Resetting robot arms to safe home position..."
    if command -v python3 &>/dev/null && [ -f "${SCRIPT_DIR}/reset_arms.py" ]; then
        # Check if ROS is still running
        if rostopic list &>/dev/null 2>&1; then
            timeout 15 python3 "${SCRIPT_DIR}/reset_arms.py" || log_warn "Failed to reset arms (timeout or error)"
        else
            log_warn "ROS not running, skipping arm reset"
        fi
    else
        log_warn "reset_arms.py not found, skipping arm reset"
    fi
    
    if [ "$REUSE_EXISTING_HARDWARE" != 1 ]; then
    # Kill camera roslaunch processes
    log_info "Stopping camera processes..."
    pkill -f "orbbec_camera.*multi_camera.launch" 2>/dev/null || true
    
    # Kill robot arm roslaunch processes
    log_info "Stopping robot arm processes..."
    pkill -f "arm_control.*arx.launch" 2>/dev/null || true
    
    # Close all terminal windows (robot arms, camera, and any remaining CAN windows)
    log_info "Closing terminal windows..."
    TERMINAL_SERVER_PID=$(pgrep gnome-terminal-server || pgrep gnome-terminal || true)
    if [ ! -z "$TERMINAL_SERVER_PID" ]; then
        # Close CAN windows (pure "bash" command)
        ps --ppid $TERMINAL_SERVER_PID -o pid,cmd 2>/dev/null | grep -E '^ *[0-9]+ bash$' | awk '{print $1}' | while read pid; do
            kill $pid 2>/dev/null || true
        done
        # Close robot arm windows (bash -c ... arm_control)
        ps --ppid $TERMINAL_SERVER_PID -o pid,cmd 2>/dev/null | grep -E "bash -c.*arm_control" | awk '{print $1}' | while read pid; do
            kill $pid 2>/dev/null || true
        done
        # Close camera window (bash -c ... orbbec_camera)
        ps --ppid $TERMINAL_SERVER_PID -o pid,cmd 2>/dev/null | grep -E "bash -c.*orbbec_camera" | awk '{print $1}' | while read pid; do
            kill $pid 2>/dev/null || true
        done
    fi
    else
        log_info "Keeping existing camera and arm driver processes running."
    fi
    
    log_info "Cleanup completed"
}

# Set trap for cleanup on exit (including when terminal is closed)
trap cleanup EXIT INT TERM HUP

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"

log_info "Starting robot demo system..."
log_info "Project root: ${PROJECT_ROOT}"

# Check if running as correct user
if [ "$USER" != "aloha" ]; then
    log_warn "This script is designed to run as user 'aloha', current user is '$USER'"
fi

# ============================================
# Step 1: Initialize CAN bus for robot arms
# ============================================
if [ "$REUSE_EXISTING_HARDWARE" = 1 ]; then
    # A failed preflight must not start the reset sequence.
    SHOULD_CLEANUP=false
    log_info "Reusing existing hardware; checking fresh camera and arm topics..."
    /usr/bin/python3 - <<'PY'
import rosgraph
import rospy
from sensor_msgs.msg import Image, JointState

rospy.init_node('aloha_existing_hardware_precheck', anonymous=True, disable_signals=True)
publishers = dict(rosgraph.Master(rospy.get_name()).getSystemState()[0])
for topic in ('/master/joint_left', '/master/joint_right'):
    if publishers.get(topic):
        raise RuntimeError('Command topic has another publisher: %s %s' % (topic, publishers[topic]))
for topic in ('/puppet/joint_left', '/puppet/joint_right'):
    message = rospy.wait_for_message(topic, JointState, timeout=5)
    if len(message.position) < 7 or (rospy.Time.now() - message.header.stamp).to_sec() > .25:
        raise RuntimeError('Invalid or stale arm feedback: ' + topic)
for topic in ('/camera_f/color/image_raw', '/camera_l/color/image_raw', '/camera_r/color/image_raw'):
    message = rospy.wait_for_message(topic, Image, timeout=5)
    if not message.data:
        raise RuntimeError('Empty camera image: ' + topic)
print('Existing hardware streams present and command topics have no publishers', flush=True)
PY
    SHOULD_CLEANUP=true
else
log_info "Step 1/4: Initializing CAN bus..."
cd /home/aloha/Documents/cobot_magic/remote_control_joint_ctrl

# Create temporary directory for CAN logs
CAN_LOG_DIR=$(mktemp -d)
log_info "CAN logs directory: ${CAN_LOG_DIR}"

# Password for sudo
PASSWORD=103

# CAN interfaces to initialize
CAN_IDS=(1 3)

# Start CAN interfaces in terminals with output logging
for i in "${CAN_IDS[@]}"; do
    gnome-terminal -t "can" -- bash -c "echo ${PASSWORD} | sudo -S slcand -o -f -s8 /dev/canable${i} can${i} 2>&1 | tee ${CAN_LOG_DIR}/can${i}.log; sudo ifconfig can${i} up 2>&1 | tee -a ${CAN_LOG_DIR}/can${i}.log; exec bash;"
done

log_info "CAN bus initialization started, waiting for interfaces to come up..."
sleep 8

# Check CAN logs for errors
log_info "Verifying CAN interfaces..."
CAN_CHECK_FAILED=0
for i in "${CAN_IDS[@]}"; do
    if [ -f "${CAN_LOG_DIR}/can${i}.log" ]; then
        if grep -i "ERROR" "${CAN_LOG_DIR}/can${i}.log" &>/dev/null; then
            log_error "CAN interface can${i} initialization failed with ERROR:"
            cat "${CAN_LOG_DIR}/can${i}.log"
            CAN_CHECK_FAILED=1
        else
            # Additional check: verify interface is actually up
            if ifconfig can${i} &>/dev/null; then
                log_info "CAN interface can${i} is up and running"
            else
                log_error "CAN interface can${i} not found in ifconfig"
                CAN_CHECK_FAILED=1
            fi
        fi
    else
        log_warn "Log file for can${i} not found, checking interface directly..."
        if ! ifconfig can${i} &>/dev/null; then
            log_error "CAN interface can${i} is not up"
            CAN_CHECK_FAILED=1
        fi
    fi
done

if [ $CAN_CHECK_FAILED -eq 1 ]; then
    log_error "Some CAN interfaces failed to initialize"
    # Clean up log directory
    rm -rf "${CAN_LOG_DIR}"
    exit 1
fi

log_info "All CAN interfaces verified successfully"
# Clean up log directory
rm -rf "${CAN_LOG_DIR}"

# Close the CAN terminal windows now that interfaces are verified
log_info "Closing CAN setup terminal windows..."
sleep 1

# Get gnome-terminal-server PID and kill its most recent CAN setup bash children
TERMINAL_SERVER_PID=$(pgrep gnome-terminal-server || pgrep gnome-terminal || true)

if [ ! -z "$TERMINAL_SERVER_PID" ]; then
    # Get bash processes that are children of gnome-terminal-server with cmd exactly "bash" (not "bash -c ...")
    # These are the CAN terminal windows (puppet windows have "bash -c ..." in their command)
    RECENT_BASH_PIDS=$(ps --ppid $TERMINAL_SERVER_PID -o pid,cmd --sort=start_time 2>/dev/null | grep -E '^ *[0-9]+ bash$' | tail -n ${#CAN_IDS[@]} | awk '{print $1}' || true)
    if [ ! -z "$RECENT_BASH_PIDS" ]; then
        for pid in $RECENT_BASH_PIDS; do
            log_info "Closing CAN terminal with PID $pid"
            kill $pid 2>/dev/null || true
        done
        log_info "CAN terminal windows closed"
    else
        log_warn "No CAN terminal windows found to close"
    fi
else
    log_warn "Could not find gnome-terminal-server to close CAN windows"
fi

# ============================================
# Step 2: Start robot arms
# ============================================
log_info "Step 2/4: Starting robot arms..."

if [ ! -f "./tools/puppet.sh" ]; then
    log_error "Puppet script not found: ./tools/puppet.sh"
    exit 1
fi

./tools/puppet.sh
log_info "Robot arm controllers started, waiting for initialization..."
sleep 8

# Check if ROS nodes are running
if ! rostopic list &>/dev/null; then
    log_warn "ROS master may not be running properly"
fi

# ============================================
# Step 3: Start cameras
# ============================================
log_info "Step 3/4: Starting cameras..."

# Check if roscore is running, if not wait a bit
if ! rostopic list &>/dev/null; then
    log_info "Waiting for roscore to start..."
    sleep 3
fi

# Start camera in a new terminal window
log_info "Launching Orbbec cameras in new terminal..."
gnome-terminal -t "camera" -- bash -c "source /home/aloha/.bashrc; roslaunch orbbec_camera multi_camera.launch; exec bash;"
log_info "Camera launched, waiting for initialization..."
sleep 10

# Verify camera topics are available
log_info "Verifying camera topics..."
CAMERA_CHECK_FAILED=0
REQUIRED_TOPICS=("/camera_f/color/image_raw" "/camera_l/color/image_raw" "/camera_r/color/image_raw")

for topic in "${REQUIRED_TOPICS[@]}"; do
    if rostopic list 2>/dev/null | grep -q "^${topic}$"; then
        log_info "Camera topic detected: ${topic}"
    else
        log_error "Camera topic NOT found: ${topic}"
        CAMERA_CHECK_FAILED=1
    fi
done

if [ $CAMERA_CHECK_FAILED -eq 1 ]; then
    log_error "Camera initialization failed - required topics not available"
    exit 1
fi
log_info "All camera topics verified successfully"
fi

# ============================================
# Step 4: Start inference
# ============================================
log_info "Step 4/4: Starting inference..."
cd "${SCRIPT_DIR}"

# Activate conda environment
log_info "Activating conda environment: lerobot..."
if ! command -v conda &>/dev/null; then
    log_error "Conda not found - conda is required for this script"
    exit 1
fi

    eval "$(conda shell.bash hook)"
if ! conda activate lerobot; then
    log_error "Failed to activate conda environment 'lerobot'"
    exit 1
fi

log_info "Conda environment 'lerobot' activated successfully"

log_info "Starting inference script..."
log_info "========================================="

# Temporarily change trap to not run cleanup immediately during inference
# This allows the inference script to finish gracefully when Ctrl+C is pressed
trap 'log_info "Interrupt received, will cleanup after inference stops..."' INT TERM HUP

# Run inference script (will block until completion or Ctrl+C)
set +e  # Temporarily disable exit on error

export HF_HUB_OFFLINE=1

python /home/aloha/Documents/casbot-lerobot/examples/rtc/eval_with_real_robot.py \
    --robot.type=aloha_follower \
    --robot.id=aloha_follower \
    --rtc.enable=true \
    --rtc.execution_horizon=30 \
    --rtc.max_guidance_weight=5.0 \
    --duration=60000 \
    --fps=25 \
    --action_queue_size_to_get_new_actions=30 \
    --task="fold a flat shoebox carton into a shoebox and put a pair of shoes in the shoebox" \
    --policy.path=/home/aloha/lerobot_model/2026/fold_shoe_boxes_and_put_into_boxes9_1 \
    --policy.chunk_size=50 \
    --policy.n_action_steps=50 \
    --policy.rtc_config.enable=true

# python /home/aloha/Documents/casbot-lerobot/examples/rtc/eval_with_real_robot.py \
#     --robot.type=aloha_follower \
#     --robot.id=aloha_follower \
#     --rtc.enable=true \
#     --rtc.execution_horizon=30 \
#     --rtc.max_guidance_weight=5.0 \
#     --duration=60000 \
#     --fps=25 \
#     --action_queue_size_to_get_new_actions=30 \
#     --task="fold a flat shoebox carton into a shoebox" \
#     --policy.path=/home/aloha/lerobot_model/2026/fold_shoe_boxes \
#     --policy.chunk_size=50 \
#     --policy.n_action_steps=50 \
#     --policy.rtc_config.enable=true


INFERENCE_EXIT_CODE=$?
set -e  # Re-enable exit on error

# Restore original trap
trap cleanup EXIT INT TERM HUP

log_info "Inference script finished with exit code: $INFERENCE_EXIT_CODE"

log_info "Demo completed"
