# Author: "Faen Zhang, zhangfaen@gmail.com".
# Original repository:
# https://github.com/zhangfaen/GRPO_DrGRPO_GSPO_from_scratch_and_benchmark
# Licensed under the Apache License, Version 2.0.

"""Backward-compatible entry point for the modular RLVR implementation.

The implementation now lives in the ``rlvr`` package. This wrapper keeps the
original command working:

    python GRPO_DrGRPO_GSPO_from_scratch_and_benchmark.py
"""

from rlvr.data import SYSTEM_PROMPT
from rlvr.experiment import main
from rlvr.logging_utils import setup_logging
from rlvr.trainer import RLVRTrainer

__all__ = ["RLVRTrainer", "SYSTEM_PROMPT", "setup_logging", "main"]


if __name__ == "__main__":
    main()
