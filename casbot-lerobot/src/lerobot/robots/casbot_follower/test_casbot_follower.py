#!/usr/bin/env python
"""
测试 CasbotFollower 接口
验证 get_observation 和 send_action 在模拟推理场景下的表现
"""

import time
import numpy as np
import torch
from pathlib import Path
from lerobot.robots.casbot_follower import CasbotFollower
from lerobot.robots.casbot_follower.config_casbot_follower import CasbotFollowerConfig

def test_get_observation(robot):
    """测试观测获取"""
    print("\n=== 测试 get_observation ===")
    
    # 测试单次获取
    print("\n1. 单次获取观测...")
    obs = robot.get_observation()
    
    print(f"观测字典键: {list(obs.keys())}")
    print(f"电机特征数量: {sum(1 for k in obs.keys() if k.endswith('.pos'))}")
    print(f"相机数量: {sum(1 for k in obs.keys() if not k.endswith('.pos'))}")
    
    # 验证数据格式
    for key, value in obs.items():
        if key.endswith('.pos'):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
    
    # 测试连续获取（模拟推理loop）
    print("\n2. 连续获取观测（10次）...")
    start_time = time.time()
    for i in range(10):
        obs = robot.get_observation()
        if i % 3 == 0:
            print(f"  第{i+1}次: 成功")
    elapsed = time.time() - start_time
    print(f"平均频率: {10/elapsed:.1f} Hz")
    
    print("✓ get_observation 测试完成")

def test_send_action(robot):
    """测试动作发送"""
    print("\n=== 测试 send_action ===")
    
    # 先获取当前状态
    print("\n1. 获取当前状态...")
    obs = robot.get_observation()
    
    # 测试1: 发送当前位置（应该不动）
    print("\n2. 发送当前位置命令...")
    action = {key: value for key, value in obs.items() if key.endswith('.pos')}
    result = robot.send_action(action)
    print(f"发送动作: {list(result.keys())[:3]}... (共{len(result)}个)")
    
    # 测试2: 使用Tensor（模拟模型输出）
    print("\n3. 使用Tensor发送动作...")
    tensor_action = {
        key: torch.tensor(value, dtype=torch.float32)
        for key, value in action.items()
    }
    result = robot.send_action(tensor_action)
    print(f"Tensor转换成功: {len(result)}个动作")
    
    # 测试3: 连续发送（模拟推理loop）
    print("\n4. 连续发送动作（30Hz，持续1秒）...")
    hz = 30
    duration = 1.0
    num_steps = int(hz * duration)
    
    start_time = time.time()
    for i in range(num_steps):
        robot.send_action(action)
        time.sleep(1/hz)
    elapsed = time.time() - start_time
    print(f"实际频率: {num_steps/elapsed:.1f} Hz (目标: {hz} Hz)")
    
    print("✓ send_action 测试完成")

def test_inference_loop(robot):
    """模拟完整推理循环"""
    print("\n=== 模拟推理循环 ===")
    
    print("执行10步推理循环（get_observation → send_action）...")
    
    for step in range(10):
        # 获取观测
        obs = robot.get_observation()
        
        # 模拟模型推理（这里只是返回当前状态）
        action = {key: value for key, value in obs.items() if key.endswith('.pos')}
        
        # 发送动作
        robot.send_action(action)
        
        if step % 3 == 0:
            print(f"  步骤 {step+1}/10 完成")
        
        time.sleep(0.03)  # 30Hz
    
    print("✓ 推理循环测试完成")

if __name__ == "__main__":
    print("开始测试 CasbotFollower 接口")
    print("确保 ROS2 节点正在运行...")
    
    try:
        current_dir = Path(__file__).parent
        yaml_path = current_dir / "casbot_w1.yaml"
        
        print(f"加载配置文件: {yaml_path}")
        config = CasbotFollowerConfig.from_yaml_file(yaml_path)
        
        robot = CasbotFollower(config)
        robot.connect()

        test_get_observation(robot)
        time.sleep(1)
        
        test_send_action(robot)
        time.sleep(1)
        
        test_inference_loop(robot)
        
        print("\n" + "="*50)
        print("所有测试通过！")
        print("="*50)

        robot.disconnect()
        
    except Exception as e:
        if robot is not None:
            robot.disconnect()
        print(f"\n测试失败: {e}")
        import traceback
        traceback.print_exc()