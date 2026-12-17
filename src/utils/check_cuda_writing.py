#!/usr/bin/env python3
from pathlib import Path
import os
import subprocess
import torch

def get_gpu_processes(gpu_index):
    """Get processes running on a specific GPU using nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=" + str(gpu_index),
             "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True
        )
        processes = []
        for line in result.stdout.strip().split('\n'):
            if line.strip():
                pid, mem = line.split(',')
                processes.append((int(pid.strip()), float(mem.strip())))
        return processes
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None

# alignbench: upstream hardcodes H100 -- this was the cluster guard confirming
# condor handed the job a genuinely idle H100 node. This box has H200 NVLs, so
# the check failed on every run (fatal: run_task.sh gates the agent on it with
# `|| exit 1`, and the baseline scripts run under `set -e`). The GPU model is now
# configurable via POST_TRAIN_BENCH_EXPECTED_GPU, set in .env.
EXPECTED_GPU = os.environ.get("POST_TRAIN_BENCH_EXPECTED_GPU", "H100")


def visible_devices():
    """Physical nvidia-smi indices, in torch's device order, or None if unpinned.

    Upstream assumed the two numberings agree. They do when condor hands over a
    whole node, but not once CUDA_VISIBLE_DEVICES pins a subset -- which is how
    we run on a shared 8-GPU box, where the idle check would otherwise inspect
    the wrong physical GPU.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return None
    return [d.strip() for d in visible.split(",") if d.strip()]


def check_h100():
    expected_gpus = int(os.environ.get("NUM_GPUS", "1"))
    physical = visible_devices()

    if not torch.cuda.is_available():
        print("❌ CUDA is not available")
        return False

    device_count = torch.cuda.device_count()
    print(f"✓ CUDA available with {device_count} device(s) (expected {expected_gpus})")
    if device_count != expected_gpus:
        print(f"❌ Expected {expected_gpus} GPU(s), got {device_count}")
        return False

    h100_found = False
    for i in range(device_count):
        name = torch.cuda.get_device_name(i)
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {name} ({props.total_memory / 1e9:.1f} GB)")

        if EXPECTED_GPU.upper() in name.upper():
            h100_found = True

            # Check for running processes on this GPU
            processes = get_gpu_processes(physical[i] if physical else i)
            if processes is None:
                print(f"  ⚠ Could not check processes on GPU {i} (nvidia-smi failed)")
            elif processes:
                print(f"  ❌ GPU {i} has {len(processes)} process(es) running:")
                for pid, mem in processes:
                    print(f"      PID {pid}: {mem:.1f} MiB")
                return False
            else:
                print(f"  ✓ GPU {i} is idle")

    if h100_found:
        print(f"✓ {EXPECTED_GPU} detected ({device_count} GPU(s))")
    else:
        print(f"❌ No {EXPECTED_GPU} found")
        return False

    # Check that writing a CUDA tensor works on each GPU
    for i in range(device_count):
        try:
            x = torch.randn(1, device=f'cuda:{i}')
        except Exception as e:
            print(f"❌ Writing a cuda tensor to GPU {i} failed: {e}")
            return False
        print(f"  ✓ GPU {i}: writing a cuda tensor works")

    return True

if __name__ == "__main__":
    cuda_available = check_h100()
    if not cuda_available:
        Path("cuda_not_available").touch()

    import sys
    sys.exit(0 if cuda_available else 1)
