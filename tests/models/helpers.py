# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Helpers shared by several model test modules."""

import torch
from torch import nn

#: Spread of the random ``lora_B`` weights. DoRA normalises the adapted weight per output channel, so the adapters'
#: effect on PE-Core-T features saturates near this value instead of growing without bound.
LORA_B_STD = 0.5


def perturb_lora_b(module: nn.Module, std: float = LORA_B_STD) -> None:
    """Give every LoRA ``B`` matrix in *module* random nonzero weights.

    PEFT initialises ``lora_B`` to zero, so fresh adapters (and DoRA, whose magnitude starts at the weight norm) leave
    every projection unchanged. A test comparing against adapted output then passes whether or not the adapters run.

    Args:
        module: Model holding PEFT LoRA or DoRA layers.
        std: Standard deviation of the new weights.
    """
    lora_b = [param for name, param in module.named_parameters() if "lora_B" in name]
    assert lora_b, "the module holds no LoRA B weights"
    with torch.no_grad():
        for param in lora_b:
            param.normal_(0.0, std)
