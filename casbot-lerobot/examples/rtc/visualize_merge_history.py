#!/usr/bin/env python

"""Visualization utilities for action queue merge operations in Real-Time Chunking (RTC)."""

import os

import matplotlib.pyplot as plt
import matplotlib.transforms as transforms

# Use layered color bands to mark different delay regions (avoiding overlap)
def span_band(ax, x0, x1, y0, y1, color, alpha=0.25, label=None):
    """Draw layered color bands at the top of the chart.
    
    Args:
        ax: matplotlib axes
        x0, x1: x-axis range (data coordinates)
        y0, y1: y-axis range (axes coordinates, 0~1)
        color: band color
        alpha: transparency
        label: legend label
    """
    # y0, y1 use axes coordinates (0~1), x uses data coordinates
    trans = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.fill_between([x0, x1], y0, y1, transform=trans,
                    color=color, alpha=alpha, linewidth=0, label=label)

BAND_H = 0.06  # Height of each color band (axes coordinates)
TOP = 1.0

def visualize_each_merge(merge_history, output_dir):
    """Standalone visualization function: analyze queue before and after merge.
    
    Generate detailed visualization charts for each merge operation, showing:
    - Queue state before merge (executed/unexecuted)
    - Queue state after merge
    - Various delay regions (estimated_delay, actual_delay, execution_horizon)
    - Original generated actions (for comparison)
    
    Args:
        merge_history: Merge history recorded by ActionQueueMonitor
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for record in merge_history:
        merge_id = record["merge_id"]
        before = record["before"]
        after = record["after"]
        debug_info = record.get("debug_info", {})
        
        if before is None:
            # First merge, no before state
            continue
        
        # Extract data
        before_queue = before["queue"]
        before_last_idx = before["last_index"]
        after_queue = after["queue"]
        
        # Extract debug information
        estimated_delay = debug_info.get("estimated_delay", 0)
        actual_delay = debug_info.get("actual_delay", 0)
        action_index_before = debug_info.get("action_index_before_inference", 0)
        estimated_latency = debug_info.get("estimated_latency", 0)
        actual_latency = debug_info.get("actual_latency", 0)
        prev_actions_len = debug_info.get("prev_actions_length", 0)
        execution_horizon = debug_info.get("execution_horizon", 0)
        postprocessed_actions_orig = debug_info.get("postprocessed_actions", None)
        
        # Create visualization
        fig, axes = plt.subplots(7, 1, figsize=(18, 12))
        
        # Title with debug information
        title = f"Merge #{merge_id} - Queue Before & After\n"
        title += f"Estimated Delay: {estimated_delay} steps ({estimated_latency:.3f}s) | "
        title += f"Actual Delay: {actual_delay} steps ({actual_latency:.3f}s) | "
        title += f"Prev Actions: {prev_actions_len} | "
        title += f"Execution Horizon: {execution_horizon}"
        fig.suptitle(title, fontsize=12, fontweight='bold')
        
        num_dims = min(7, before_queue.shape[1])
        
        for dim in range(num_dims):
            ax = axes[dim]
            #### Stack three narrow bands vertically
            if estimated_delay > 0:
                delay_start = action_index_before
                delay_end = action_index_before + estimated_delay
                span_band(ax, delay_start, delay_end, TOP-BAND_H*1, TOP-BAND_H*0,
                        color='gold', alpha=0.25,
                        label=f'Estimated Delay ({estimated_delay} steps)' if dim == 0 else None)

            if actual_delay > 0:
                actual_delay_start = action_index_before
                actual_delay_end = action_index_before + actual_delay
                span_band(ax, actual_delay_start, actual_delay_end, TOP-BAND_H*2, TOP-BAND_H*1,
                        color='hotpink', alpha=0.25,
                        label=f'Actual Delay ({actual_delay} steps)' if dim == 0 else None)

            if execution_horizon > 0:
                horizon_start = action_index_before
                horizon_end = action_index_before + execution_horizon
                span_band(ax, horizon_start, horizon_end, TOP-BAND_H*3, TOP-BAND_H*2,
                        color='purple', alpha=0.25,
                        label=f'Execution Horizon ({execution_horizon})' if dim == 0 else None)

            ### Critical indexes
            # Mark merge point (red dashed line)
            if before_last_idx > 0:
                ax.axvline(before_last_idx, color='red', 
                          linestyle='--', alpha=0.7, linewidth=2,
                          label='Merge Point' if dim == 0 else '')
            
            # Mark action_index_before_inference (orange dotted line)
            if action_index_before > 0 and action_index_before != before_last_idx:
                ax.axvline(action_index_before, color='orange', 
                          linestyle=':', alpha=0.6, linewidth=2,
                          label=f'Inference Start (idx={action_index_before})' if dim == 0 else '')
            
            # Plot queue before merge
            # Executed part (gray)
            executed = before_queue[:before_last_idx, dim]
            ax.plot(range(len(executed)), executed.cpu().numpy(), 
                   'o-', color='gray', alpha=0.5, linewidth=1, 
                   markersize=3, label='Last Chunk (executed)' if dim == 0 else '')
            
            # Unexecuted part (blue)
            remaining = before_queue[before_last_idx:, dim]
            ax.plot(range(before_last_idx, len(before_queue)), 
                   remaining.cpu().numpy(), 
                   'o-', color='blue', linewidth=2, 
                   markersize=4, label='Last Chunk (remained)' if dim == 0 else '')
            
            # Plot original generated postprocessed_actions (orange dashed line, for comparison)
            if postprocessed_actions_orig is not None:
                orig_actions_dim = postprocessed_actions_orig[:(before_last_idx-action_index_before), dim]
                x_offset_orig = action_index_before
                ax.plot(range(x_offset_orig, x_offset_orig + len(orig_actions_dim)), 
                       orig_actions_dim.cpu().numpy(), 
                       'o:', color='green', linewidth=1.5, 
                       markersize=3, alpha=0.6, 
                       label='New Chunk (discarded after merge)' if dim == 0 else '')
            
            # Plot queue after merge (green)
            after_queue_dim = after_queue[:, dim]
            # Start plotting from merge point
            x_offset = before_last_idx
            ax.plot(range(x_offset, x_offset + len(after_queue_dim)), 
                   after_queue_dim.cpu().numpy(), 
                   'o-', color='green', linewidth=2, 
                   markersize=4, alpha=0.8, label='New Chunk (remained after merge)' if dim == 0 else '')
            
            ax.set_ylabel(f"Dim {dim}", fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Only show legend on the first subplot
            if dim == 0:
                ax.legend(loc='upper left', fontsize=7, ncol=2)
        
        axes[-1].set_xlabel("Action Index", fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/merge_{merge_id}.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved visualization: merge_{merge_id}.png")
