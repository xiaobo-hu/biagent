#!/usr/bin/env python3
"""Compatibility entry point for the shared ALOHA reset implementation."""
from pathlib import Path
import runpy

RESET_IMPL = Path(__file__).resolve().parents[1] / 'examples/liujn_real/client/reset_arms.py'
if __name__ == '__main__':
    runpy.run_path(str(RESET_IMPL), run_name='__main__')
else:
    globals().update({key: value for key, value in runpy.run_path(str(RESET_IMPL)).items()
                      if not key.startswith('__')})
