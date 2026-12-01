"""This module holds small helpers for the scripts."""
import os

import torch

GPU_CAP_GB = 3.0                           # the default hard cap on this process's GPU memory (GB)


def cap_gpu_memory():
    """This function caps this process's GPU memory at GPU_CAP_GB gigabytes, or at the environment variable GPU_CAP_GB.

    Use it in every script that runs on a workstation GPU that also drives the displays.  Past the card's memory the
    Windows driver spills into system RAM instead of raising out-of-memory, kernels then exceed the 2 s watchdog, and the
    display driver resets.  With the cap, PyTorch raises a plain OutOfMemoryError instead.  On a cluster node, set
    GPU_CAP_GB to the card's size.
    """
    if not torch.cuda.is_available():
        return
    cap = float(os.environ.get("GPU_CAP_GB", GPU_CAP_GB))
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
