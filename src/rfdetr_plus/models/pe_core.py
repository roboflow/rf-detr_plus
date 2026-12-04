# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""PE-Core-T encoder and backbone for the RFDETRAtto / RFDETRFemto / RFDETRPico models.

The encoder is Meta's Perception Encoder PE-Core-T vision trunk (timm ``vit_pe_core_tiny_patch16_384``) run with
windowed attention: tokens are split into ``num_windows x num_windows`` windows, and the blocks listed in
``out_feature_indexes`` attend over the full image. PE uses both a learned absolute position embedding and 2D RoPE; the
class token gets a no-op RoPE so each window's copy of it carries no position.

Importing this module registers :class:`PECoreBackbone` with ``rfdetr`` for ``ModelConfig.encoder == "pe_core_t"``.
"""

from __future__ import annotations

import math
import os
import types
import warnings
from contextvars import ContextVar
from typing import Any

import timm
import torch
from rfdetr.models.backbone import register_backbone
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.utilities.logger import get_logger
from timm.layers import Format, apply_rot_embed_cat, resample_abs_pos_embed
from timm.layers.attention import AttentionRope
from torch import Tensor, nn
from torch.nn.functional import scaled_dot_product_attention
from torch.utils.checkpoint import checkpoint

logger = get_logger()
_CPU_EXPORT: ContextVar[bool] = ContextVar("pe_cpu_export", default=False)

__all__ = [
    "PE_CORE_T_ENCODER",
    "PECoreBackbone",
    "PECoreEncoder",
]

#: ``ModelConfig.encoder`` value selecting the PE-Core-T backbone.
PE_CORE_T_ENCODER = "pe_core_t"
#: timm architecture of the PE-Core-T vision trunk.
PE_CORE_T_TIMM_ARCH = "vit_pe_core_tiny_patch16_384"


def apply_windowing_with_rope(
    x: Tensor, ropes: Tensor, num_windows: int, patch_size: int, height: int, width: int
) -> tuple[Tensor, Tensor]:
    """Split patch tokens and their RoPE rows into ``num_windows x num_windows`` windows.

    Unlike DINOv2's windowing, RoPE cannot be pre-fused into the tokens, so its rows are windowed the same way as the
    tokens to keep each token's absolute position.

    Args:
        x: Patch tokens ``(B, H * W, C)`` in row-major grid order, without the class token.
        ropes: RoPE rows ``(H * W, D)`` in the same order, shared across the batch.
        num_windows: Windows per side.
        patch_size: Patch size, used to derive the token grid from ``height`` and ``width``.
        height: Input image height in pixels.
        width: Input image width in pixels.

    Returns:
        Windowed tokens ``(B * num_windows**2, H * W / num_windows**2, C)`` and windowed RoPE rows
        ``(num_windows**2, H * W / num_windows**2, D)``.
    """
    num_h_patches = height // patch_size
    num_w_patches = width // patch_size
    num_windows_squared = num_windows**2
    batch, tokens, channels = x.shape
    _, rope_dim = ropes.shape
    tokens_per_window = tokens // num_windows_squared
    num_h_patches_per_window = num_h_patches // num_windows
    num_w_patches_per_window = num_w_patches // num_windows

    x = x.view(batch, num_windows, num_h_patches_per_window, num_windows, num_w_patches_per_window, channels)
    x = x.permute(0, 1, 3, 2, 4, 5)
    x = x.reshape(batch * num_windows_squared, tokens_per_window, channels)

    ropes = ropes.view(num_windows, num_h_patches_per_window, num_windows, num_w_patches_per_window, rope_dim)
    ropes = ropes.permute(0, 2, 1, 3, 4)
    ropes = ropes.reshape(num_windows_squared, tokens_per_window, rope_dim)
    return x, ropes


def undo_windowing(x: Tensor, num_windows: int, patch_size: int, height: int, width: int) -> Tensor:
    """Merge windowed patch tokens back into row-major grid order.

    Args:
        x: Windowed tokens ``(B * num_windows**2, H * W / num_windows**2, C)``, without class tokens.
        num_windows: Windows per side.
        patch_size: Patch size, used to derive the token grid from ``height`` and ``width``.
        height: Input image height in pixels.
        width: Input image width in pixels.

    Returns:
        Tokens ``(B, H * W, C)``.
    """
    num_h_patches = height // patch_size
    num_w_patches = width // patch_size
    num_windows_squared = num_windows**2
    windowed_batch, tokens_per_window, channels = x.shape
    batch = windowed_batch // num_windows_squared
    num_h_patches_per_window = num_h_patches // num_windows
    num_w_patches_per_window = num_w_patches // num_windows

    x = x.view(batch, num_windows, num_windows, num_h_patches_per_window, num_w_patches_per_window, channels)
    x = x.permute(0, 1, 3, 2, 4, 5)
    return x.reshape(batch, tokens_per_window * num_windows_squared, channels)


def _half_rope_permutation(dim: int) -> Tensor:
    """Channel order that moves interleaved RoPE pairs ``(2i, 2i + 1)`` to ``(i, i + dim / 2)``: evens, then odds."""
    return torch.cat([torch.arange(0, dim, 2), torch.arange(1, dim, 2)])


def _half_rope_table(rope: Tensor) -> Tensor:
    """Re-order interleaved ``[sin | cos]`` RoPE rows for half-layout channels and fold rotate-half's sign into sin.

    ``x * cos + rotate_half(x) * sin`` with ``rotate_half(x) = cat(-x2, x1)`` becomes ``x * cos + cat(x2, x1) * sin'``
    with ``sin' = cat(-s, s)``: no Neg op (ONNX Runtime's CoreML EP does not support Neg and splits the graph on it).
    """
    dim = rope.shape[-1] // 2
    perm = _half_rope_permutation(dim).to(rope.device)
    sin, cos = rope[..., :dim][..., perm], rope[..., dim:][..., perm]
    return torch.cat([-sin[..., : dim // 2], sin[..., dim // 2 :], cos], dim=-1)


def _source_file(function: object) -> str:
    """The file *function* is written in, or ``""`` when it carries no Python code."""
    code = getattr(function, "__code__", None)
    return "" if code is None else code.co_filename


def _calls_as_stock_linear(module: nn.Module) -> bool:
    """Whether calling *module* looks like ``linear(x, module.weight, module.bias)``.

    Only then may the export read the weight instead of calling the module. These modifications are detected: a wrapper
    module or subclass, a forward or forward pre-hook (on the module or for all modules), a compiled call, and a method
    replaced on the instance, such as ``forward``.

    Monkeypatching ``nn.Linear`` or other ``torch`` internals on the class is unsupported, and detection there is best
    effort: ``forward`` counts as modified unless it is the one in torch's ``linear`` source, and ``__call__``,
    ``_call_impl`` and ``_slow_forward`` (the path a module call takes while ``torch.jit`` traces) count as modified
    unless their code is in a ``torch`` source file, which lets the wrappers torch's own tracers install pass
    (``torch.export`` swaps ``nn.Module.__call__``). A patch these checks miss, for example one wrapped in a ``torch``
    decorator or one of attribute lookup (``__getattribute__``), may be left out of the exported graph without a
    warning.
    """
    if type(module) is not nn.Linear:
        return False
    torch_source = os.path.dirname(torch.__file__) + os.sep
    dispatch = (nn.Linear.__call__, nn.Linear._call_impl, nn.Linear._slow_forward)
    stock_class = (
        getattr(nn.Linear.forward, "__qualname__", None) == "Linear.forward"
        and _source_file(nn.Linear.forward) == nn.modules.linear.__file__
        and all(_source_file(function).startswith(torch_source) for function in dispatch)
    )
    shadows = any(callable(getattr(nn.Linear, name, None)) for name in vars(module))
    stock_instance = not shadows and module._compiled_call_impl is None
    registry = nn.modules.module
    hooked = (
        module._forward_hooks
        or module._forward_pre_hooks
        or registry._global_forward_hooks
        or registry._global_forward_pre_hooks
    )
    return stock_class and stock_instance and not hooked


def _export_attention_forward(
    self: AttentionRope,
    x: Tensor,
    rope: Tensor | None = None,
    attn_mask: Tensor | None = None,
    is_causal: bool = False,
) -> Tensor:
    """timm's ``AttentionRope.forward`` for export graphs, applying RoPE to every token directly.

    timm applies RoPE as ``cat([q[:, :, :npt], rope(q[:, :, npt:])], dim=2)``. This encoder sets ``npt`` to 0 (the class
    token has a no-op RoPE row instead), which makes the first operand an empty slice: an identity in PyTorch, but
    onnx2tf (``format="tflite"``) reads it as the whole tensor and doubles the token axis. The values are unchanged.

    The block's ``fused_attn`` choice is kept: scaled-dot-product attention when it is on, timm's explicit softmax path
    when it is off (``timm.layers.set_exportable`` turns it off for export). The explicit path takes no causal mask.

    With ``half_rope_rows`` set by :meth:`PECoreEncoder.export`, q and k come out of the qkv projection in half-RoPE
    channel order (a row gather of the weight, folded at export, when :func:`_calls_as_stock_linear` holds; otherwise a
    gather of the qkv output at run time) and RoPE rotates two contiguous halves
    against the table :meth:`PECoreEncoder.rope_for_grid` re-orders to match, instead of timm's interleaved
    ``x[..., ::2]`` / ``x[..., 1::2]`` stride-2 slices, which are slow on Qualcomm HTP, ONNX Runtime CPU and CoreML.
    Attention is unchanged: q.k is invariant under a permutation shared by q and k, and v keeps its order.

    Raises:
        NotImplementedError: If ``fused_attn`` is off and ``is_causal`` is set.
    """
    B, N, _ = x.shape
    compact_cpu = _CPU_EXPORT.get()
    rows = getattr(self, "half_rope_rows", None)
    half_layout = rows is not None and rope is not None and not compact_cpu
    if half_layout:
        rows = rows.to(x.device)
        if _calls_as_stock_linear(self.qkv):
            bias = None if self.qkv.bias is None else self.qkv.bias[rows]
            qkv = torch.nn.functional.linear(x, self.qkv.weight[rows], bias)
        else:
            # Calling this qkv may compute something its ``weight`` alone does not (PEFT's unmerged LoRA/DoRA terms,
            # a pruning pre-hook): run it and gather its output channels, which equals gathering the effective rows.
            warnings.warn(
                "A PE-Core-T qkv is not called as a stock nn.Linear (for example it is wrapped, hooked or patched), so "
                "export gathers its output at run time, which is slower on some runtimes.",
                stacklevel=1,
            )
            qkv = self.qkv(x)[..., rows]
    else:
        qkv = self.qkv(x)
    q, k, v = qkv.reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    if compact_cpu:
        if rope is None or getattr(self, "rotate_half", False) or attn_mask is not None or is_causal:
            raise ValueError("Unsupported PE rotary attention configuration for compact CPU export")
        sin, cos = rope.chunk(2, dim=-1)
        sin = sin[..., ::2].reshape(B, N, self.head_dim // 2)
        cos = cos[..., ::2].reshape(B, N, self.head_dim // 2)
        q = _RotaryCPU.apply(q, cos, sin)
        k = _RotaryCPU.apply(k, cos, sin)
    elif half_layout:
        sin, cos = rope.chunk(2, dim=-1)  # sin pre-signed by _half_rope_table
        q = (q * cos + torch.cat(q.chunk(2, dim=-1)[::-1], dim=-1) * sin).type_as(v)
        k = (k * cos + torch.cat(k.chunk(2, dim=-1)[::-1], dim=-1) * sin).type_as(v)
    elif rope is not None:
        half = getattr(self, "rotate_half", False)
        q = apply_rot_embed_cat(q, rope, half=half).type_as(v)
        k = apply_rot_embed_cat(k, rope, half=half).type_as(v)
    if compact_cpu:
        x = _AttentionCPU.apply(q, k, v)
    elif self.fused_attn:
        x = scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=is_causal
        )
    else:
        if is_causal:
            raise NotImplementedError("The export attention without fused_attn does not support is_causal.")
        attn = (q * self.scale) @ k.transpose(-2, -1)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:  # timm turns a boolean keep-mask into a -inf bias
                attn_mask = torch.zeros_like(attn).masked_fill(~attn_mask, float("-inf"))
            attn = attn + attn_mask
        x = self.attn_drop(attn.softmax(dim=-1)) @ v
    x = x.transpose(1, 2).reshape(B, N, self.attn_dim)
    return self.proj_drop(self.proj(self.norm(x)))


def _supports_export_attention(attn: nn.Module) -> bool:
    """Whether :func:`_export_attention_forward` reproduces this block (plain fused-QKV timm RoPE attention)."""
    return (
        type(attn) is AttentionRope
        and attn.qkv is not None
        and getattr(attn, "gate", None) is None
        and getattr(attn, "num_kv_groups", 1) == 1
        and not attn.num_prefix_tokens
    )


def _normalize_block_indexes(indexes: list[int], depth: int) -> list[int]:
    """Validate block indexes against *depth* and return them as sorted, non-negative integers.

    Args:
        indexes: Block indexes; negative values count from the last block.
        depth: Number of blocks in the trunk.

    Returns:
        The distinct indexes in ascending order, which is the order the feature maps are produced in.

    Raises:
        ValueError: If *indexes* is empty, an index is out of range or two indexes name the same block.
    """
    if not indexes:
        raise ValueError("out_feature_indexes must name at least one block.")
    normalized = []
    for index in indexes:
        if not -depth <= index < depth:
            raise ValueError(f"out_feature_indexes entry {index} is out of range for a trunk with {depth} blocks.")
        normalized.append(index % depth)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"out_feature_indexes {list(indexes)} names the same block more than once.")
    return sorted(normalized)


@torch.compiler.disable
def _resample_pos_embed(pos_embed: Tensor, grid: tuple[int, int], stored_grid: tuple[int, int]) -> Tensor:
    """Resample a ``(1, 1 + H * W, C)`` position embedding (class token first) from *stored_grid* to *grid*.

    Kept out of ``torch.compile`` graphs, like rfdetr's DINOv2 position-embedding interpolation: every new input size
    would otherwise recompile the encoder. Antialiasing is off on MPS, which has no antialiased bicubic kernel.
    """
    return resample_abs_pos_embed(
        pos_embed,
        new_size=list(grid),
        old_size=list(stored_grid),
        num_prefix_tokens=1,
        antialias=pos_embed.device.type != "mps",
    )


def get_pe_lr_decay_rate(name: str, lr_decay_rate: float = 1.0, num_layers: int = 12) -> float:
    """Layer-wise learning-rate decay multiplier for a PE-Core-T (timm naming) parameter.

    Embeddings and the class token form layer 0, block ``i`` is layer ``i + 1``, and every other parameter gets the
    undecayed rate: the final norm, the heads and ``norm_pre``, the norm applied to the embedded tokens before the first
    block. ``norm_pre`` is deliberately not part of layer 0, which keeps the layer assignment the released weights were
    trained with.

    Args:
        name: Full parameter name, e.g. ``"backbone.0.encoder.model.blocks.3.attn.qkv.weight"``.
        lr_decay_rate: Per-layer decay factor.
        num_layers: Number of decayed layers above layer 0.

    Returns:
        ``lr_decay_rate ** (num_layers + 1 - layer_id)``.
    """
    layer_id = num_layers + 1
    if name.startswith("backbone"):
        if ".pos_embed" in name or ".patch_embed" in name or ".cls_token" in name or ".reg_token" in name:
            layer_id = 0
        elif ".blocks." in name and ".residual." not in name:
            layer_id = int(name[name.find(".blocks.") :].split(".")[2]) + 1
    return lr_decay_rate ** (num_layers + 1 - layer_id)


def get_pe_weight_decay_rate(name: str, weight_decay_rate: float = 1.0) -> float:
    """Weight-decay multiplier for a PE-Core-T parameter: zero for embeddings, tokens, biases and norms.

    Args:
        name: Full parameter name.
        weight_decay_rate: Multiplier for every other parameter.

    Returns:
        ``0.0`` or ``weight_decay_rate``.
    """
    if (
        ("pos_embed" in name)
        or ("rel_pos" in name)
        or ("bias" in name)
        or ("norm" in name)
        or ("cls_token" in name)
        or ("reg_token" in name)
        or ("patch_embed" in name)
    ):
        weight_decay_rate = 0.0
    return weight_decay_rate


class PECoreEncoder(nn.Module):
    """PE-Core-T trunk returning windowed-attention feature maps at ``out_feature_indexes``.

    Inputs at any resolution divisible by ``patch_size * num_windows`` are accepted, square or not. The position
    embedding is resampled to the input's patch grid and RoPE is rebuilt for it inside the forward pass; parameters and
    buffers are never modified, so multi-scale training keeps optimizing the original ``pos_embed``. Stochastic depth
    follows timm's build-time ``drop_path`` schedule; rfdetr's per-step drop-path schedule does not reach timm blocks.

    Args:
        out_feature_indexes: Blocks whose outputs are returned; these blocks use full (unwindowed) attention.
        shape: Native ``(height, width)`` input resolution, baked into the graph by :meth:`export`.
        patch_size: Patch size of the patch embedding.
        num_windows: Windows per side for windowed attention.
        positional_encoding_size: Side length, in patches, of the stored position-embedding grid.
        load_pretrained_weights: Initialize the trunk from timm's pretrained PE-Core-T weights (resampled by timm to
            ``patch_size`` and the position grid).
        drop_path: Stochastic-depth rate of the trunk blocks.
        gradient_checkpointing: Checkpoint block activations during training.

    Raises:
        ValueError: If ``out_feature_indexes`` holds an out-of-range or duplicate block index (negative indexes count
            from the last block).
    """

    def __init__(
        self,
        out_feature_indexes: list[int],
        shape: tuple[int, int],
        patch_size: int,
        num_windows: int,
        positional_encoding_size: int,
        load_pretrained_weights: bool = False,
        drop_path: float = 0.0,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model = timm.create_model(
            PE_CORE_T_TIMM_ARCH,
            pretrained=load_pretrained_weights,
            patch_size=patch_size,
            img_size=positional_encoding_size * patch_size,
            drop_path_rate=drop_path,
        )
        # The CLIP attention-pool head never runs here; drop it so it is neither stored, optimized nor exported.
        self.model.attn_pool = None
        self.model.head = nn.Identity()
        self.model.global_pool = ""
        # Patch-embed any input size to an NHWC grid; the forward adds (and if needed resamples) the position embedding.
        self.model.dynamic_img_size = True
        self.model.patch_embed.strict_img_size = False
        self.model.patch_embed.output_fmt = Format.NHWC
        self.model.patch_embed.flatten = False
        # The class token gets a no-op RoPE row instead of being skipped as a prefix token, so every window's copy of it
        # and the full-attention merge of all copies line up with their RoPE rows.
        for block in self.model.blocks:
            block.attn.num_prefix_tokens = 0
        self.model.set_grad_checkpointing(gradient_checkpointing)

        self.out_feature_indexes = _normalize_block_indexes(out_feature_indexes, len(self.model.blocks))
        self.shape = tuple(shape)
        self.patch_size = patch_size
        self.num_windows = num_windows
        self._out_feature_channels = [self.model.embed_dim] * len(self.out_feature_indexes)
        # Original position embedding and its grid, kept by the first export bake so a later bake resamples from it
        # rather than from an already-resampled copy. A plain attribute: never part of the state dict or the optimizer.
        self._pristine_pos_embed: Tensor | None = None
        self._pristine_grid: tuple[int, int] | None = None

    @torch.compiler.disable
    def rope_for_grid(self, grid_h: int, grid_w: int) -> Tensor:
        """RoPE rows ``(grid_h * grid_w, D)`` for a patch grid, without touching the cached rows.

        Args:
            grid_h: Patch rows.
            grid_w: Patch columns.

        Returns:
            The cached rows for the stored grid; otherwise the rows timm's ``update_feat_shape`` would compute. Each
            row is ``[sin | cos]`` in timm's interleaved channel order, except while :meth:`export` has switched on the
            half RoPE layout (every block on the export attention, none with ``rotate_half``, all q/k norms
            ``nn.Identity``) and the compact CPU export of ``export_cpu_onnx()`` is not running. Then the sin and cos
            halves each have their columns re-ordered evens then odds, and the first half of the re-ordered sin columns
            is negated, which folds rotate-half's sign into the table.
        """
        rope = self.model.rope
        if (grid_h, grid_w) == tuple(rope.feat_shape):
            rows = rope.get_embed()
        else:
            device, dtype = rope.pos_embed.device, rope.pos_embed.dtype
            if hasattr(rope, "_build_embed_cat"):  # timm >= 1.0.31 dropped ``_get_pos_embed_values``
                rows = rope._build_embed_cat([grid_h, grid_w], rope.bands, device=device, dtype=dtype)
            else:
                rows = rope._get_pos_embed_values([grid_h, grid_w], device=device, dtype=dtype)
        if getattr(self, "_half_rope", False) and not _CPU_EXPORT.get():
            rows = _half_rope_table(rows)  # export graphs only, matching the blocks' half_rope_rows
        return rows

    def set_export_shape(self, shape: tuple[int, int]) -> None:
        """Bake position embeddings for *shape* before export tracing (called by ``rfdetr``'s export preparation).

        May be called repeatedly with different shapes: each call re-bakes from the original position embedding, so
        the result equals a single bake at that shape.

        Args:
            shape: ``(height, width)`` the graph is exported at.
        """
        self.shape = tuple(shape)
        self.export()

    def export(self) -> None:
        """Bake the position embedding and RoPE for ``shape`` so the traced forward never resamples.

        Runtime pos_embed resampling uses antialiased bicubic interpolation, which ONNX cannot express. Attention also
        switches to :func:`_export_attention_forward`, which computes the same values up to floating-point rounding
        without the empty slice onnx2tf misreads (TFLite conversion of the half layout below is untested); a block it
        cannot reproduce keeps timm's forward, with a warning. Eager use after ``export()`` sees the model in its
        baked, export-time configuration. Idempotent for an unchanged ``shape``; after ``shape`` changes, the next call
        re-bakes from the original position embedding so interpolation losses never accumulate.

        If every block switches, none uses ``rotate_half`` and every q/k norm is an ``nn.Identity``, the half RoPE
        layout is switched on as well: each block's ``half_rope_rows`` re-orders its q and k channels evens then odds
        per head, and :meth:`rope_for_grid` returns its rows in the matching order with rotate-half's sign folded into
        sin, so RoPE rotates two contiguous channel halves instead of stride-2 slices. A qkv that passes
        :func:`_calls_as_stock_linear` has its weight and bias rows gathered, which the constant folding of ONNX export
        removes; one that fails it, for example an unmerged PEFT LoRA or DoRA layer or a pruned linear, runs as is, with
        a warning, and has its output channels gathered at run time. Monkeypatching ``nn.Linear`` or other ``torch``
        internals on the class is unsupported: detection there is best effort, and a missed patch may be left out of the
        exported graph. Otherwise every ``half_rope_rows`` is ``None`` and RoPE keeps timm's channel order. The compact
        CPU export of ``export_cpu_onnx()`` ignores the half layout while it traces and keeps the interleaved order.
        """
        grid = (self.shape[0] // self.patch_size, self.shape[1] // self.patch_size)
        baked_grid = tuple(self.model.patch_embed.grid_size)
        if grid != baked_grid:
            if self._pristine_pos_embed is None:
                self._pristine_pos_embed = self.model.pos_embed.detach().clone()
                self._pristine_grid = baked_grid
            source = self._pristine_pos_embed.to(device=self.model.pos_embed.device, dtype=self.model.pos_embed.dtype)
            with torch.no_grad():
                # clone: the baked parameter must never share storage with the snapshot it is re-baked from
                pos_embed = (
                    source.clone()
                    if grid == self._pristine_grid
                    else _resample_pos_embed(source, grid, self._pristine_grid)
                )
            self.model.pos_embed = nn.Parameter(pos_embed)
            self.model.patch_embed.grid_size = grid
            self.model.rope.update_feat_shape(grid)
        unswapped = 0
        for block in self.model.blocks:
            attn = block.attn
            if _supports_export_attention(attn):
                attn.forward = types.MethodType(_export_attention_forward, attn)
            else:
                unswapped += 1
        # Half-layout RoPE for the export graph: every block must take the export forward, rotate interleaved pairs
        # and have no per-channel q/k norm, since the permutation is applied to q and k right after the projection.
        self._half_rope = not unswapped and all(
            not getattr(b.attn, "rotate_half", False)
            and isinstance(b.attn.q_norm, nn.Identity)
            and isinstance(b.attn.k_norm, nn.Identity)
            for b in self.model.blocks
        )
        for block in self.model.blocks:
            attn = block.attn
            if self._half_rope:
                rows = torch.arange(3 * attn.num_heads * attn.head_dim).view(3, attn.num_heads, attn.head_dim)
                rows[:2] = rows[:2][..., _half_rope_permutation(attn.head_dim)]  # q and k only
                attn.half_rope_rows = rows.flatten()
            else:
                attn.half_rope_rows = None
        if unswapped:
            logger.warning(
                "%d of %d PE-Core-T attention blocks keep timm's forward in the export graph; onnx2tf (tflite) may "
                "misread its empty-prefix RoPE concatenation.",
                unswapped,
                len(self.model.blocks),
            )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Adapt a checkpoint to this encoder before loading it.

        - A ``pos_embed`` saved at another position grid is resampled to this encoder's grid, as ``rfdetr`` does for
          DINOv2 position embeddings when ``resolution`` (and with it ``positional_encoding_size``) differs.
        - PE-CLIP attention-pool / head weights, present in PE-Core-T CLIP checkpoints, are dropped: this encoder never
          runs them.
        - A patch-embedding kernel of another patch size is rejected with a clear error.

        Raises:
            ValueError: If the checkpoint's patch size differs from this encoder's.
        """
        unused_head = (f"{prefix}model.attn_pool.", f"{prefix}model.head.")
        for unused_key in [k for k in state_dict if k.startswith(unused_head)]:
            del state_dict[unused_key]
        kernel = state_dict.get(f"{prefix}model.patch_embed.proj.weight")
        own_kernel = self.model.patch_embed.proj.weight
        if isinstance(kernel, Tensor) and kernel.shape != own_kernel.shape:
            raise ValueError(
                f"The checkpoint's PE-Core-T patch embedding {tuple(kernel.shape)} does not match this encoder's "
                f"{tuple(own_kernel.shape)}: it was trained with patch_size={kernel.shape[-1]}, but the model is "
                f"configured with patch_size={self.patch_size}. Keep the default patch_size to load these weights."
            )
        # Loaded weights replace the position embedding, so a snapshot taken before them would re-bake stale weights.
        self._pristine_pos_embed = None
        self._pristine_grid = None
        key = f"{prefix}model.pos_embed"
        incoming = state_dict.get(key)
        own = self.model.pos_embed
        if isinstance(incoming, Tensor) and incoming.ndim == 3 and incoming.shape != own.shape:
            src_side = math.isqrt(incoming.shape[1] - 1)
            if src_side * src_side + 1 == incoming.shape[1] and incoming.shape[2] == own.shape[2]:
                grid = tuple(self.model.patch_embed.grid_size)
                state_dict[key] = _resample_pos_embed(incoming, grid, (src_side, src_side))
                logger.debug("Resampled %s from a %dx%d to a %dx%d grid.", key, src_side, src_side, *grid)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, x: Tensor) -> list[Tensor]:
        """Encode images into one ``(B, C, H / patch_size, W / patch_size)`` map per ``out_feature_indexes`` entry.

        Args:
            x: Images ``(B, 3, H, W)`` with ``H`` and ``W`` divisible by ``patch_size * num_windows``.

        Returns:
            Feature maps after the trunk's final norm, one per ``out_feature_indexes`` entry.

        Raises:
            ValueError: If ``H`` or ``W`` is not divisible by ``patch_size * num_windows``.
        """
        model = self.model
        patch_size, num_windows = self.patch_size, self.num_windows
        batch, _, height, width = x.shape
        block_size = patch_size * num_windows
        if height % block_size or width % block_size:
            raise ValueError(
                f"PE-Core-T input height and width must be divisible by {block_size} "
                f"(patch_size={patch_size} * num_windows={num_windows}), got {height}x{width}."
            )
        grid_h, grid_w = height // patch_size, width // patch_size
        take_indices, max_index = self.out_feature_indexes, self.out_feature_indexes[-1]

        # Class token + position embedding, as timm's `_pos_embed` does, but resampling only when the grid differs
        # from the stored one: timm also resamples non-square grids of the stored size, which would put antialiased
        # bicubic interpolation into a baked non-square export graph. RoPE is rebuilt here too because timm's
        # `get_embed` returns the cached rows for any grid.
        x = model.patch_embed(x).reshape(batch, grid_h * grid_w, -1)
        pos_embed = model.pos_embed
        stored_grid = tuple(model.patch_embed.grid_size)
        if (grid_h, grid_w) != stored_grid:
            pos_embed = _resample_pos_embed(pos_embed, (grid_h, grid_w), stored_grid)
        x = torch.cat((model.cls_token.expand(batch, -1, -1), x), dim=1) + pos_embed
        x = model.pos_drop(x)
        rope = self.rope_for_grid(grid_h, grid_w)
        x = model.norm_pre(x)

        num_windows_squared = num_windows**2
        rope_dim = rope.shape[-1]
        # RoPE rows are [sin, cos]; sin=0, cos=1 leaves the class token unrotated.
        no_op_rope = torch.cat(
            [
                torch.zeros(rope_dim // 2, device=x.device, dtype=rope.dtype),
                torch.ones(rope_dim // 2, device=x.device, dtype=rope.dtype),
            ]
        )
        if num_windows > 1:
            cls_token = x[:, :1]
            x, windowed_rope = apply_windowing_with_rope(x[:, 1:], rope, num_windows, patch_size, height, width)
            # repeat_interleave keeps the class-token copies batch-major, matching the window order above; the token
            # is identical across images here, so only backward summation order depends on it.
            x = torch.cat((cls_token.repeat_interleave(num_windows_squared, dim=0), x), dim=1)
            windowed_rope = torch.cat(
                (no_op_rope.unsqueeze(0).unsqueeze(0).expand(num_windows_squared, 1, rope_dim), windowed_rope), dim=1
            )
            full_rope = windowed_rope.view(num_windows_squared * windowed_rope.shape[1], rope_dim)
            windowed_rope = windowed_rope.repeat(batch, 1, 1).unsqueeze(1)
        else:
            full_rope = torch.cat((no_op_rope.unsqueeze(0), rope), dim=0)
            windowed_rope = full_rope

        intermediates = []
        for index, block in enumerate(model.blocks[: max_index + 1]):
            full_attention = num_windows > 1 and index in self.out_feature_indexes
            if full_attention:
                _, tokens, channels = x.shape
                x = x.view(batch, num_windows_squared * tokens, channels)
            block_rope = full_rope if full_attention else windowed_rope
            if model.grad_checkpointing and not torch.jit.is_scripting():
                x = checkpoint(block, x, rope=block_rope, use_reentrant=False)
            else:
                x = block(x, rope=block_rope)
            if full_attention:
                _, tokens, channels = x.shape
                x = x.view(batch * num_windows_squared, tokens // num_windows_squared, channels)
            if index in take_indices:
                intermediates.append(model.norm(x))

        features = []
        for y in intermediates:
            y = y[:, 1:]
            if num_windows > 1:
                y = undo_windowing(y, num_windows, patch_size, height, width)
            features.append(y.reshape(batch, grid_h, grid_w, -1).permute(0, 3, 1, 2).contiguous())
        return features


class PECoreBackbone(Backbone):
    """``rfdetr`` backbone with the PE-Core-T encoder and its layer-wise learning-rate rules."""

    def _build_encoder(
        self,
        name: str,
        *,
        out_feature_indexes: list[int] | None,
        target_shape: tuple[int, int],
        gradient_checkpointing: bool,
        load_pretrained_weights: bool,
        patch_size: int,
        num_windows: int,
        positional_encoding_size: int,
        drop_path: float,
        window_block_indexes: list[int] | None,
        **kwargs: Any,
    ) -> nn.Module:
        """Build the PE-Core-T encoder; ``out_feature_indexes`` sets the full-attention blocks, all others are windowed.

        Extra keyword arguments are ignored: ``rfdetr`` documents that the hook's keyword set may grow, and an override
        must accept the additions.

        Raises:
            ValueError: If ``out_feature_indexes`` is empty or ``window_block_indexes`` is set.
        """
        if not out_feature_indexes:
            raise ValueError("out_feature_indexes must be non-empty for the PE-Core-T encoder.")
        if window_block_indexes is not None:
            raise ValueError(
                "window_block_indexes is not supported by the PE-Core-T encoder; the blocks in out_feature_indexes "
                "use full attention and every other block is windowed."
            )
        return PECoreEncoder(
            out_feature_indexes=out_feature_indexes,
            shape=target_shape,
            patch_size=patch_size,
            num_windows=num_windows,
            positional_encoding_size=positional_encoding_size,
            load_pretrained_weights=load_pretrained_weights,
            drop_path=drop_path,
            gradient_checkpointing=gradient_checkpointing,
        )

    def get_named_param_lr_pairs(self, args: Any, prefix: str = "backbone.0") -> dict[str, dict[str, Any]]:
        """Per-parameter learning rate and weight decay for the trainable encoder parameters.

        Layer 0 holds the embeddings, so ``num_layers`` is the last output block index (as the encoder normalised it)
        plus 2.

        Args:
            args: Namespace with ``lr_encoder``, ``lr_vit_layer_decay``, ``lr_component_decay``, ``weight_decay`` and
                ``out_feature_indexes``; the encoder's own normalised indexes take precedence over the latter.
            prefix: Name prefix of this backbone inside the detector.

        Returns:
            ``{parameter name: {"params", "lr", "weight_decay"}}`` for every trainable encoder parameter.
        """
        out_feature_indexes = getattr(getattr(self, "encoder", None), "out_feature_indexes", None)
        num_layers = max(out_feature_indexes or args.out_feature_indexes) + 2
        named_param_lr_pairs = {}
        for name, param in self.named_parameters():
            name = f"{prefix}.{name}"
            if f"{prefix}.encoder" in name and param.requires_grad:
                lr = (
                    args.lr_encoder
                    * get_pe_lr_decay_rate(name, lr_decay_rate=args.lr_vit_layer_decay, num_layers=num_layers)
                    * args.lr_component_decay**2
                )
                named_param_lr_pairs[name] = {
                    "params": param,
                    "lr": lr,
                    "weight_decay": args.weight_decay * get_pe_weight_decay_rate(name),
                }
        return named_param_lr_pairs


register_backbone(PE_CORE_T_ENCODER, PECoreBackbone)


class _RotaryCPU(torch.autograd.Function):
    """Trace interleaved RoPE as one ONNX RotaryEmbedding with per-window tables."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        even, odd = x[..., ::2], x[..., 1::2]
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)

    @staticmethod
    def symbolic(g: Any, x: Any, cos: Any, sin: Any) -> Any:
        return g.op("rfdetr_pe::RotaryEmbedding", x, cos, sin, interleaved_i=1).setType(x.type())


class _AttentionCPU(torch.autograd.Function):
    """Trace unmasked scaled dot-product attention as one ONNX Attention operator."""

    @staticmethod
    def forward(ctx: Any, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return scaled_dot_product_attention(q, k, v)

    @staticmethod
    def symbolic(g: Any, q: Any, k: Any, v: Any) -> Any:
        return g.op("rfdetr_pe::Attention", q, k, v).setType(q.type())
