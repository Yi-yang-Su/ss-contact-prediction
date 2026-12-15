"""Resolve one environment-selected device for archived single-GPU drivers."""
import os
import subprocess
import sys

def device_id():
    selected = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not selected or selected == '-1':
        return None
    if ',' in selected:
        raise RuntimeError('Assign exactly one visible GPU to this historical driver')
    if selected.startswith('GPU-'):
        return selected
    if not selected.isdecimal():
        raise RuntimeError('Use a single GPU identifier or host index')
    return subprocess.check_output(['nvidia-smi','-i',selected,'--query-gpu=uuid',
        '--format=csv,noheader'],text=True).strip()

def interpreter():
    return os.environ.get('SS_PYTHON') or sys.executable
