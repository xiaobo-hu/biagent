#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Monitor for tracking action queue merge operations in Real-Time Chunking (RTC)."""

import time

import torch


class ActionQueueMonitor:
    """纯粹记录merge前后的queue状态，不做任何分析
    
    这个类用于记录RTC中action queue的merge操作，保存完整的queue状态
    用于后续分析和可视化。
    
    Attributes:
        merge_history: 记录所有merge操作的历史
        _before_snapshot: 临时存储merge前的快照
        _debug_info: 临时存储调试信息
    """
    
    def __init__(self):
        self.merge_history = []
        self._before_snapshot = None
        self._debug_info = None
    
    def on_before_merge(self, action_queue, debug_info=None):
        """记录merge前的完整queue状态
        
        Args:
            action_queue: ActionQueue实例
            debug_info: 调试信息字典，包含estimated_delay, actual_delay等
        """
        snapshot = action_queue.get_queue_snapshot()
        if snapshot["queue"] is None:
            self._before_snapshot = None
            self._debug_info = debug_info
            return
        
        self._before_snapshot = {
            "timestamp": time.time(),
            **snapshot,
        }
        self._debug_info = debug_info
    
    def on_after_merge(self, action_queue):
        """记录merge后的完整queue状态"""
        snapshot = action_queue.get_queue_snapshot()
        after_snapshot = {
            "timestamp": time.time(),
            **snapshot,
        }
        
        # 保存merge前后的对比
        self.merge_history.append({
            "merge_id": len(self.merge_history),
            "before": self._before_snapshot,
            "after": after_snapshot,
            "debug_info": self._debug_info,  # 保存调试信息
        })
        
        self._before_snapshot = None
        self._debug_info = None
    
    def save_to_file(self, filepath):
        """保存记录到文件，供后续分析
        
        Args:
            filepath: 保存路径（.pt格式）
        """
        torch.save(self.merge_history, filepath)
    
    def load_from_file(self, filepath):
        """从文件加载记录
        
        Args:
            filepath: 加载路径（.pt格式）
        """
        self.merge_history = torch.load(filepath)
