# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for the PE-Core-T encoder and backbone behind RFDETRAtto / RFDETRFemto / RFDETRPico.

All encoders here are built from timm's architecture without pretrained weights, so the tests run offline.
"""

import copy
import io
import subprocess
import sys
import warnings
from argparse import Namespace
from collections.abc import Callable

import pytest
import torch
from rfdetr.models.backbone import build_backbone
from timm.layers import resample_abs_pos_embed
from timm.layers.attention import AttentionRope
from torch.nn.modules.module import register_module_forward_hook, register_module_forward_pre_hook
from torch.utils.hooks import RemovableHandle

from rfdetr_plus.models import pe_core
from rfdetr_plus.models.pe_core import (
    _CPU_EXPORT,
    PE_CORE_T_ENCODER,
    PECoreBackbone,
    PECoreEncoder,
    _export_attention_forward,
    apply_windowing_with_rope,
    get_pe_lr_decay_rate,
    get_pe_weight_decay_rate,
    undo_windowing,
)
from tests._markers import _requires_onnx, _requires_peft
from tests.models.helpers import constant_gathers, onnx_constants, perturb_lora_b, strided_slices, torchscript_trace

_OUT_FEATURE_INDEXES = [2, 5, 8, 11]
#: Absolute tolerance ``torch.testing.assert_close`` applies to float32, and so ``_assert_export_matches_eager``.
_FP32_ATOL = 1e-5
#: Keyword arguments of ``PECoreBackbone._build_encoder`` for a small valid encoder.
_BUILD_KWARGS = {
    "out_feature_indexes": _OUT_FEATURE_INDEXES,
    "target_shape": (160, 160),
    "gradient_checkpointing": False,
    "load_pretrained_weights": False,
    "patch_size": 20,
    "num_windows": 2,
    "positional_encoding_size": 8,
    "drop_path": 0.0,
    "window_block_indexes": None,
}


def _assert_export_matches_eager(eager: list[torch.Tensor], exported: list[torch.Tensor]) -> None:
    """Export features equal eager ones up to fp32 rounding.

    The export graph permutes q/k channels into the half RoPE layout, which changes the summation order of the
    attention logits but not their value, so bit equality is not expected.
    """
    assert len(eager) == len(exported)
    for expected, actual in zip(eager, exported):
        torch.testing.assert_close(actual, expected)


def _encoder(
    patch_size: int = 20, num_windows: int = 2, grid: int = 8, out_feature_indexes: list[int] | None = None, **kwargs
) -> PECoreEncoder:
    side = grid * patch_size
    return PECoreEncoder(
        out_feature_indexes=_OUT_FEATURE_INDEXES if out_feature_indexes is None else out_feature_indexes,
        shape=(side, side),
        patch_size=patch_size,
        num_windows=num_windows,
        positional_encoding_size=grid,
        load_pretrained_weights=False,
        **kwargs,
    )


def _add_dora_adapters(encoder: PECoreEncoder) -> PECoreEncoder:
    """Wrap every qkv projection in a DoRA adapter with nonzero weights, as ``backbone_lora`` does before merging."""
    from peft import LoraConfig, inject_adapter_in_model  # local: the package is optional

    inject_adapter_in_model(LoraConfig(r=16, lora_alpha=16, use_dora=True, target_modules=["qkv"]), encoder)
    perturb_lora_b(encoder)
    return encoder.eval()


def _double_the_output(_inputs: tuple[torch.Tensor], output: torch.Tensor) -> torch.Tensor:
    return output * 2


def _double_the_input(inputs: tuple[torch.Tensor]) -> tuple[torch.Tensor]:
    return (inputs[0] * 2,)


def _register_output_doubling_hook(module: torch.nn.Module) -> None:
    module.register_forward_hook(lambda _module, *args: _double_the_output(*args))


def _register_input_doubling_pre_hook(module: torch.nn.Module) -> None:
    module.register_forward_pre_hook(lambda _module, *args: _double_the_input(*args))


def _replace_instance_forward(module: torch.nn.Module) -> None:
    stock = module.forward
    module.forward = lambda x: stock(x) * 2


def _replace_instance_call_impl(module: torch.nn.Module) -> None:
    stock = module._call_impl
    module._call_impl = lambda x: stock(x) * 2


#: Patches the ``nn.Linear`` method named by its argument before the package is imported, then restores it: the
#: predicate must refuse the patch and accept the stock class however late it was imported.
_PATCH_BEFORE_IMPORT = """
import sys

import torch

name = sys.argv[1]
stock = getattr(torch.nn.Linear, name)
setattr(torch.nn.Linear, name, lambda self, *args, **kwargs: stock(self, *args, **kwargs) * 2)
from rfdetr_plus.models.pe_core import _calls_as_stock_linear

assert not _calls_as_stock_linear(torch.nn.Linear(4, 4)), "a patch applied before import passed as stock"
setattr(torch.nn.Linear, name, stock)
assert _calls_as_stock_linear(torch.nn.Linear(4, 4)), "the stock class was refused"
"""


class _SubclassedAttention(AttentionRope):
    """timm's RoPE attention under another type, which the export attention does not claim to reproduce."""


def _subclass_the_first_attention(encoder: PECoreEncoder) -> None:
    encoder.model.blocks[0].attn.__class__ = _SubclassedAttention


def _rotate_half_in_the_first_block(encoder: PECoreEncoder) -> None:
    encoder.model.blocks[0].attn.rotate_half = True


def _random_affine_layer_norm(dim: int) -> torch.nn.LayerNorm:
    """A LayerNorm with random weight and bias: the default affine commutes with a channel permutation."""
    norm = torch.nn.LayerNorm(dim)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    return norm


def _q_norm_in_the_first_block(encoder: PECoreEncoder) -> None:
    attn = encoder.model.blocks[0].attn
    attn.q_norm = _random_affine_layer_norm(attn.head_dim)


def _k_norm_in_the_first_block(encoder: PECoreEncoder) -> None:
    attn = encoder.model.blocks[0].attn
    attn.k_norm = _random_affine_layer_norm(attn.head_dim)


class TestWindowing:
    """Window partitioning of tokens and their RoPE rows."""

    def test_undo_inverts_apply(self) -> None:
        tokens = torch.randn(2, 8 * 8, 5)
        rope = torch.randn(8 * 8, 4)

        windowed, _ = apply_windowing_with_rope(tokens, rope, num_windows=2, patch_size=10, height=80, width=80)

        assert windowed.shape == (2 * 4, 16, 5)
        assert torch.equal(undo_windowing(windowed, num_windows=2, patch_size=10, height=80, width=80), tokens)

    def test_rope_rows_follow_their_tokens(self) -> None:
        """Every windowed token keeps the RoPE row of its absolute grid position."""
        grid, num_windows = 6, 3
        token_ids = torch.arange(grid * grid, dtype=torch.float32)
        tokens = token_ids.view(1, -1, 1).repeat(2, 1, 1)
        rope = token_ids.view(-1, 1).repeat(1, 4)

        windowed, windowed_rope = apply_windowing_with_rope(
            tokens, rope, num_windows=num_windows, patch_size=1, height=grid, width=grid
        )

        assert windowed_rope.shape == (num_windows**2, (grid // num_windows) ** 2, 4)
        for batch in range(2):
            window_block = windowed[batch * num_windows**2 : (batch + 1) * num_windows**2, :, 0]
            assert torch.equal(window_block, windowed_rope[..., 0])


class TestPECoreEncoder:
    """Construction, runtime resolution changes, checkpoint loading and export of the encoder."""

    @pytest.mark.parametrize(
        ("patch_size", "num_windows"),
        [
            pytest.param(20, 1, id="atto-like"),
            pytest.param(16, 2, id="femto-like"),
            pytest.param(20, 2, id="pico-like"),
        ],
    )
    def test_returns_one_feature_map_per_out_index(self, patch_size: int, num_windows: int) -> None:
        encoder = _encoder(patch_size=patch_size, num_windows=num_windows).eval()
        side = 8 * patch_size

        with torch.no_grad():
            feats = encoder(torch.randn(2, 3, side, side))

        assert encoder._out_feature_channels == [192] * 4
        assert [tuple(f.shape) for f in feats] == [(2, 192, 8, 8)] * 4

    def test_trunk_matches_timm_architecture(self) -> None:
        encoder = _encoder(patch_size=20, grid=19)

        assert encoder.model.pretrained_cfg["architecture"] == "vit_pe_core_tiny_patch16_384"
        assert tuple(encoder.model.patch_embed.proj.weight.shape) == (192, 3, 20, 20)
        assert tuple(encoder.model.pos_embed.shape) == (1, 1 + 19 * 19, 192)
        assert all(block.attn.num_prefix_tokens == 0 for block in encoder.model.blocks)

    def test_unused_clip_head_is_dropped(self) -> None:
        encoder = _encoder()

        assert encoder.model.attn_pool is None
        assert isinstance(encoder.model.head, torch.nn.Identity)
        assert not [name for name in encoder.state_dict() if "attn_pool" in name or name.startswith("model.head.")]

    def test_positional_encoding_size_sets_the_position_grid(self) -> None:
        encoder = PECoreEncoder(
            out_feature_indexes=_OUT_FEATURE_INDEXES,
            shape=(320, 320),
            patch_size=20,
            num_windows=1,
            positional_encoding_size=10,
            load_pretrained_weights=False,
        )

        assert tuple(encoder.model.pos_embed.shape) == (1, 1 + 10 * 10, 192)
        assert tuple(encoder.model.patch_embed.grid_size) == (10, 10)

    def test_off_resolution_forward_leaves_state_untouched(self) -> None:
        """A forward at another resolution must not replace or resample any parameter or buffer.

        Resizing the trunk in place (timm ``set_input_size``) would swap ``pos_embed`` for a new Parameter outside the
        optimizer and resample it down and back up on every multi-scale step.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).train()
        pos_embed = encoder.model.pos_embed
        pos_before = pos_embed.detach().clone()
        state_before = {k: v.clone() for k, v in encoder.state_dict().items()}
        rope_before = encoder.model.rope.get_embed().clone()

        feats = encoder(torch.randn(1, 3, 240, 240))
        sum(f.sum() for f in feats).backward()

        assert encoder.model.pos_embed is pos_embed
        assert torch.equal(encoder.model.pos_embed.detach(), pos_before)
        assert pos_embed.grad is not None
        assert pos_embed.grad.abs().sum() > 0
        assert tuple(encoder.model.patch_embed.grid_size) == (8, 8)
        assert torch.equal(encoder.model.rope.get_embed(), rope_before)
        assert all(torch.equal(v, state_before[k]) for k, v in encoder.state_dict().items())

    def test_off_resolution_uses_resampled_position_embedding(self) -> None:
        """Another resolution sees the build-grid pos_embed resampled to its grid, exactly as a trunk built there."""
        encoder = _encoder(patch_size=20, num_windows=1, grid=8).eval()
        rebuilt = _encoder(patch_size=20, num_windows=1, grid=12).eval()
        state = encoder.state_dict()
        state["model.pos_embed"] = resample_abs_pos_embed(
            state["model.pos_embed"], new_size=(12, 12), old_size=(8, 8), num_prefix_tokens=1
        )
        rebuilt.load_state_dict(state)
        images = torch.randn(1, 3, 240, 240)

        with torch.no_grad():
            got, expected = encoder(images), rebuilt(images)

        assert all(torch.equal(a, b) for a, b in zip(got, expected))

    @pytest.mark.parametrize("grid", [8, 12, 19, 24, 28])
    def test_rope_for_grid_matches_timm_feature_shape_update(self, grid: int) -> None:
        """``rope_for_grid`` must equal what timm computes after ``update_feat_shape`` (guards the timm API)."""
        encoder = _encoder(grid=8)
        reference = copy.deepcopy(encoder.model.rope)
        reference.update_feat_shape((grid, grid))

        assert torch.equal(encoder.rope_for_grid(grid, grid), reference.get_embed())

    def test_load_state_dict_resamples_position_grid(self) -> None:
        """A checkpoint from another position grid loads with pos_embed resampled to this encoder's grid."""
        source = _encoder(patch_size=20, grid=8)
        with torch.no_grad():
            source.model.pos_embed.normal_()
        target = _encoder(patch_size=20, grid=10)

        target.load_state_dict(source.state_dict())

        expected = resample_abs_pos_embed(
            source.model.pos_embed.detach(), new_size=(10, 10), old_size=(8, 8), num_prefix_tokens=1
        )
        assert torch.equal(target.model.pos_embed.detach(), expected)
        assert torch.equal(target.model.patch_embed.proj.weight, source.model.patch_embed.proj.weight)

    def test_input_not_divisible_by_window_block_raises(self) -> None:
        encoder = _encoder(patch_size=20, num_windows=2, grid=8)

        with pytest.raises(ValueError, match="divisible by 40"):
            encoder(torch.randn(1, 3, 180, 180))

    def test_export_matches_eager_at_build_resolution(self) -> None:
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        images = torch.randn(2, 3, 160, 160)
        with torch.no_grad():
            eager = encoder(images)

        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        _assert_export_matches_eager(eager, exported)

    def test_export_bakes_a_different_shape(self) -> None:
        """``export()`` bakes pos_embed and RoPE for ``shape`` so tracing never resamples at runtime."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        images = torch.randn(1, 3, 240, 240)
        with torch.no_grad():
            eager = encoder(images)

        encoder.shape = (240, 240)
        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        assert tuple(encoder.model.patch_embed.grid_size) == (12, 12)
        assert tuple(encoder.model.pos_embed.shape) == (1, 1 + 12 * 12, 192)
        _assert_export_matches_eager(eager, exported)

    def test_export_bakes_a_non_square_shape(self) -> None:
        """A non-square export shape must trace without runtime resampling, and match eager at that shape."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        images = torch.randn(1, 3, 160, 240)
        with torch.no_grad():
            eager = encoder(images)

        encoder.set_export_shape((160, 240))
        with torch.no_grad():
            traced = torchscript_trace(encoder, images, check_trace=False)
            exported = traced(images)

        assert "upsample_bicubic2d" not in str(traced.inlined_graph)
        _assert_export_matches_eager(eager, exported)

    def test_export_matches_eager_off_the_baked_grid(self) -> None:
        """An encoder exported at 160x160 and run at 160x240 matches the eager encoder at 160x240.

        Off the baked grid the forward resamples pos_embed and builds uncached RoPE rows, which must take the half RoPE
        layout too, so they line up with the re-ordered q and k channels of every block.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        images = torch.randn(1, 3, 160, 240)
        with torch.no_grad():
            eager = encoder(images)

        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        assert all(block.attn.half_rope_rows is not None for block in encoder.model.blocks)
        _assert_export_matches_eager(eager, exported)

    @pytest.mark.parametrize("num_windows", [1, 2])
    def test_export_attention_changes_only_the_exported_copy(self, num_windows: int) -> None:
        """``export()`` swaps in the export attention on the copy being exported; the eager model keeps timm's."""
        encoder = _encoder(patch_size=20, num_windows=num_windows, grid=8).eval()
        images = torch.randn(2, 3, 160, 160)
        with torch.no_grad():
            eager = encoder(images)

        exported_copy = copy.deepcopy(encoder)
        exported_copy.export()
        with torch.no_grad():
            exported = exported_copy(images)

        assert all("forward" not in block.attn.__dict__ for block in encoder.model.blocks)
        assert all(block.attn.forward.__func__ is _export_attention_forward for block in exported_copy.model.blocks)
        _assert_export_matches_eager(eager, exported)

    @_requires_peft
    def test_export_keeps_unmerged_lora_adapters(self) -> None:
        """An exported encoder whose qkv still carries unmerged DoRA adapters matches the adapted eager encoder.

        rfdetr bakes the export shape (``set_export_shape``, hence ``export()``) while ``backbone_lora`` adapters still
        wrap qkv, and merges them only afterwards. The half RoPE layout must therefore run the wrapper rather than read
        its base weight, which would drop the adapter terms from every export forward before the merge.
        """
        encoder = _add_dora_adapters(_encoder(patch_size=20, num_windows=2, grid=8))
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            adapted = encoder(images)

        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        assert all(block.attn.half_rope_rows is not None for block in encoder.model.blocks)
        _assert_export_matches_eager(adapted, exported)

    @pytest.mark.parametrize(
        "modify",
        [
            pytest.param(_register_output_doubling_hook, id="forward-hook"),
            pytest.param(_register_input_doubling_pre_hook, id="forward-pre-hook"),
            pytest.param(_replace_instance_forward, id="instance-forward"),
            pytest.param(_replace_instance_call_impl, id="instance-call-impl"),
        ],
    )
    def test_export_matches_modified_linear_qkv(self, modify: Callable[[torch.nn.Module], None]) -> None:
        """A modified ``nn.Linear`` qkv keeps its type, but reading its weight would drop the change from the export.

        ``torch.nn.utils.prune`` recomputes ``weight`` in a forward pre-hook; ``accelerate`` replaces ``forward`` on
        the instance.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        for block in encoder.model.blocks:
            modify(block.attn.qkv)
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            hooked = encoder(images)

        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        assert all(block.attn.half_rope_rows is not None for block in encoder.model.blocks)
        _assert_export_matches_eager(hooked, exported)

    @pytest.mark.parametrize(
        ("register", "hook"),
        [
            pytest.param(register_module_forward_hook, _double_the_output, id="global-forward-hook"),
            pytest.param(register_module_forward_pre_hook, _double_the_input, id="global-forward-pre-hook"),
        ],
    )
    def test_export_matches_globally_hooked_qkv(
        self, register: Callable[..., RemovableHandle], hook: Callable[..., object]
    ) -> None:
        """A hook registered for all modules leaves qkv's own hook tables empty, yet changes what it computes."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        projections = {block.attn.qkv for block in encoder.model.blocks}
        images = torch.randn(1, 3, 160, 160)

        with register(lambda module, *args: hook(*args) if module in projections else None):
            with torch.no_grad():
                hooked = encoder(images)
            encoder.export()
            with torch.no_grad():
                exported = encoder(images)

        _assert_export_matches_eager(hooked, exported)

    @pytest.mark.parametrize("name", ["forward", "__call__", "_call_impl"])
    def test_export_matches_patched_linear_class(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """A patch on ``nn.Linear`` itself leaves every instance looking stock, yet changes what calling it computes."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        stock = getattr(torch.nn.Linear, name)
        monkeypatch.setattr(torch.nn.Linear, name, lambda module, x: stock(module, x) * 1.5)
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            patched = encoder(images)

        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        _assert_export_matches_eager(patched, exported)

    @pytest.mark.parametrize("target", ["class", "instance"])
    def test_export_matches_patched_traced_call(self, target: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """While ``torch.jit`` traces, a module call goes through ``_slow_forward``, which an eager call never does."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        stock = torch.nn.Linear._slow_forward
        if target == "class":
            monkeypatch.setattr(torch.nn.Linear, "_slow_forward", lambda module, x: stock(module, x) * 1.5)
        else:
            for block in encoder.model.blocks:
                qkv = block.attn.qkv
                monkeypatch.setattr(qkv, "_slow_forward", lambda x, qkv=qkv: stock(qkv, x) * 1.5)
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            patched = torchscript_trace(encoder, (images,), strict=False)(images)

        encoder.export()
        with torch.no_grad():
            exported = torchscript_trace(encoder, (images,), strict=False)(images)

        _assert_export_matches_eager(patched, exported)

    @pytest.mark.parametrize("name", ["forward", "__call__", "_call_impl", "_slow_forward"])
    def test_linear_patch_before_import_not_stock(self, name: str) -> None:
        subprocess.run([sys.executable, "-c", _PATCH_BEFORE_IMPORT, name], check=True)  # noqa: S603  # fixed script

    def test_stock_qkv_stays_folded_under_torch_export(self) -> None:
        """``torch.export`` swaps ``nn.Module.__call__`` for its own wrapper while tracing: that is still stock."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        encoder.export()

        with warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            torch.export.export(encoder, (torch.randn(1, 3, 160, 160),), strict=False)

        assert not [record for record in caught if "stock nn.Linear" in str(record.message)]

    def test_export_warns_on_unfoldable_qkv(self) -> None:
        """The runtime gather costs speed on some runtimes, so it is announced rather than silent."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        encoder.model.blocks[0].attn.qkv.register_forward_hook(lambda *_: None)
        encoder.export()

        with pytest.warns(UserWarning, match="gathers its output at run time") as caught, torch.no_grad():
            encoder(torch.randn(1, 3, 160, 160))

        sources = {record.filename for record in caught if "gathers its output" in str(record.message)}
        assert sources == {pe_core.__file__}

    @_requires_peft
    def test_lora_adapters_move_features_far_beyond_the_export_tolerance(self) -> None:
        """The adapters of the unmerged-adapter export test change every feature map by over 1000x its tolerance.

        Control for ``test_export_keeps_unmerged_lora_adapters``: adapters too weak to move the features past the
        export-vs-eager tolerance would let that test pass even with the adapter terms dropped.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            plain = encoder(images)

        with torch.no_grad():
            adapted = _add_dora_adapters(encoder)(images)

        assert min(float((a - p).abs().max()) for a, p in zip(adapted, plain)) > 1000 * _FP32_ATOL

    @_requires_onnx
    @pytest.mark.parametrize("num_windows", [1, 2])
    def test_compact_onnx_attention_matches_timm(self, num_windows: int) -> None:
        """Check the runtime's fused RoPE and attention against timm, including window and prefix ordering."""
        import onnx
        import onnxruntime

        from rfdetr_plus.models.pe_cpu_export import _upgrade_attention

        torch.manual_seed(17)
        encoder = _encoder(patch_size=20, num_windows=num_windows, grid=8).eval()
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            eager = encoder(images)
        encoder.export()
        buffer = io.BytesIO()
        token = _CPU_EXPORT.set(True)
        try:
            torch.onnx.export(encoder, (images,), buffer, opset_version=20, dynamo=False, input_names=["image"])
        finally:
            _CPU_EXPORT.reset(token)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        graph = _upgrade_attention(onnx.load_from_string(buffer.getvalue()))
        session = onnxruntime.InferenceSession(graph.SerializeToString(), options, providers=["CPUExecutionProvider"])
        actual = session.run(None, {"image": images.numpy()})
        assert len(actual) == len(eager)
        for expected, features in zip(eager, actual):
            torch.testing.assert_close(torch.from_numpy(features), expected, atol=2e-5, rtol=1e-4)

    @_requires_onnx
    def test_export_graph_has_no_empty_tensors(self) -> None:
        """timm's RoPE concat with an empty prefix slice is gone from export graphs: onnx2tf (TFLite) misreads it."""
        import onnx  # local: the package is optional

        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        encoder.export()
        buffer = io.BytesIO()
        torch.onnx.export(encoder, (torch.randn(1, 3, 160, 160),), buffer, opset_version=17, dynamo=False)

        graph = onnx.shape_inference.infer_shapes(onnx.load_from_string(buffer.getvalue())).graph
        dims = {value.name: value.type.tensor_type.shape.dim for value in graph.value_info}
        # Data tensors only: 1-D shape vectors from shape arithmetic may legitimately be empty.
        empty = [
            name
            for name, shape in dims.items()
            if len(shape) >= 2 and any(dim.HasField("dim_value") and dim.dim_value == 0 for dim in shape)
        ]
        assert not empty

    def test_export_keeps_the_state_dict(self) -> None:
        """The half RoPE layout lives in export-only constants; parameters and buffers are untouched."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        before = {name: tensor.clone() for name, tensor in encoder.state_dict().items()}

        encoder.export()

        after = encoder.state_dict()
        assert after.keys() == before.keys()
        assert all(torch.equal(after[name], tensor) for name, tensor in before.items())

    @_requires_onnx
    def test_export_graph_has_no_strided_slices_neg_or_constant_gathers(self) -> None:
        """RoPE exports as contiguous halves, with the half-layout channel order folded into constants.

        The graph has no stride-2 Slice (slow on Qualcomm HTP, ONNX Runtime CPU and CoreML), no Neg (unsupported by
        ONNX Runtime's CoreML EP, which splits the graph on it) and no gather over a constant, such as a row gather of
        the qkv weight left for every run. Gathers over ``Shape`` outputs are shape arithmetic and may stay.
        """
        import onnx  # local: the package is optional

        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        encoder.export()
        buffer = io.BytesIO()
        torch.onnx.export(encoder, (torch.randn(1, 3, 160, 160),), buffer, opset_version=17, dynamo=False)

        graph = onnx.load_from_string(buffer.getvalue()).graph
        constants = onnx_constants(graph)
        assert not strided_slices(graph.node, constants)
        assert not [node for node in graph.node if node.op_type == "Neg"]
        assert not constant_gathers(graph.node, constants)
        # A qkv that stopped folding would gather its output at run time: only shape arithmetic may gather.
        producers = {output: node.op_type for node in graph.node for output in node.output}
        assert all(producers.get(node.input[0]) == "Shape" for node in graph.node if node.op_type == "Gather")

    def test_repeated_export_shapes_match_a_single_bake(self) -> None:
        """Baking 200x200 and then 240x240 gives the pos_embed of a single 240x240 bake.

        rfdetr's hook contract allows ``set_export_shape`` to be called again with another shape. Resampling the
        already-resampled 10x10 embedding would add a second interpolation loss; the re-bake must start from the
        original 8x8 one instead.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8)
        direct = copy.deepcopy(encoder)

        encoder.set_export_shape((200, 200))
        encoder.set_export_shape((240, 240))
        direct.set_export_shape((240, 240))

        assert tuple(encoder.model.patch_embed.grid_size) == (12, 12)
        assert torch.equal(encoder.model.pos_embed.detach(), direct.model.pos_embed.detach())
        assert torch.equal(encoder.model.rope.get_embed(), direct.model.rope.get_embed())

    def test_rebake_to_the_build_shape_restores_the_original_embedding(self) -> None:
        """Exporting at another shape and back leaves the original position embedding, not a resampled copy."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8)
        original = encoder.model.pos_embed.detach().clone()

        encoder.set_export_shape((240, 240))
        encoder.set_export_shape((160, 160))

        assert tuple(encoder.model.patch_embed.grid_size) == (8, 8)
        assert torch.equal(encoder.model.pos_embed.detach(), original)

    def test_export_follows_a_changed_shape(self) -> None:
        """An already-baked encoder re-bakes for a changed shape, not keeping the old bake, and matches eager there.

        Exporting twice at the build shape and then at 240x240 must leave the bake, cached RoPE and half RoPE layout of
        the new shape: the features equal the eager encoder's at 240x240, taken before any export.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        images = torch.randn(1, 3, 240, 240)
        with torch.no_grad():
            eager = encoder(images)

        encoder.export()
        encoder.export()
        encoder.set_export_shape((240, 240))
        with torch.no_grad():
            exported = encoder(images)

        assert tuple(encoder.model.patch_embed.grid_size) == (12, 12)
        assert tuple(encoder.model.pos_embed.shape) == (1, 1 + 12 * 12, 192)
        _assert_export_matches_eager(eager, exported)

    def test_pristine_position_embedding_stays_out_of_the_state_dict(self) -> None:
        """The re-bake snapshot is neither a parameter nor a buffer, so checkpoints and optimizers never see it."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8)
        keys_before = set(encoder.state_dict())
        parameters_before = len(list(encoder.parameters()))

        encoder.set_export_shape((240, 240))

        assert set(encoder.state_dict()) == keys_before
        assert len(list(encoder.parameters())) == parameters_before

    def test_export_attention_follows_a_disabled_fused_attn(self) -> None:
        """With ``fused_attn`` off (as ``timm.layers.set_exportable`` does) the export attention is still swapped in.

        The swap used to be skipped silently in that mode, leaving timm's empty-prefix RoPE concat in the export graph.
        The explicit softmax path must give the same features as timm's own non-fused forward.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        for block in encoder.model.blocks:
            block.attn.fused_attn = False
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            eager = encoder(images)

        exported_copy = copy.deepcopy(encoder)
        exported_copy.export()
        with torch.no_grad():
            exported = exported_copy(images)

        assert all(block.attn.forward.__func__ is _export_attention_forward for block in exported_copy.model.blocks)
        for a, b in zip(eager, exported):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "out_feature_indexes",
        [
            pytest.param([12], id="past-the-last-block"),
            pytest.param([-13], id="before-the-first-block"),
            pytest.param([2, 2], id="duplicate"),
            pytest.param([2, -10], id="duplicate-through-a-negative-index"),
            pytest.param([], id="empty"),
        ],
    )
    def test_invalid_out_feature_indexes_raise(self, out_feature_indexes: list[int]) -> None:
        """Bad block indexes fail at construction, not at the first forward pass."""
        with pytest.raises(ValueError, match="out_feature_indexes"):
            _encoder(out_feature_indexes=out_feature_indexes)

    def test_out_feature_indexes_are_normalised(self) -> None:
        """Negative and unsorted indexes become the sorted, non-negative blocks the feature maps come from."""
        encoder = _encoder(out_feature_indexes=[11, 2, -7]).eval()
        reference = _encoder(out_feature_indexes=[2, 5, 11]).eval()
        reference.load_state_dict(encoder.state_dict())
        images = torch.randn(1, 3, 160, 160)

        with torch.no_grad():
            got, expected = encoder(images), reference(images)

        assert encoder.out_feature_indexes == [2, 5, 11]
        assert encoder._out_feature_channels == [192] * 3
        assert all(torch.equal(a, b) for a, b in zip(got, expected))

    def test_rebake_does_not_alias_the_snapshot(self) -> None:
        """An in-place update of the baked pos_embed must not change the snapshot later re-bakes start from."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8)
        original = encoder.model.pos_embed.detach().clone()
        encoder.set_export_shape((240, 240))
        encoder.set_export_shape((160, 160))

        with torch.no_grad():
            encoder.model.pos_embed.add_(1.0)
        encoder.set_export_shape((240, 240))
        encoder.set_export_shape((160, 160))

        assert torch.equal(encoder.model.pos_embed.detach(), original)

    def test_loading_weights_after_a_bake_is_not_discarded_by_a_rebake(self) -> None:
        """A re-bake after ``load_state_dict`` resamples the loaded position embedding, not the pre-load snapshot."""
        encoder = _encoder(patch_size=20, num_windows=2, grid=8)
        encoder.set_export_shape((240, 240))
        source = _encoder(patch_size=20, num_windows=2, grid=12)
        with torch.no_grad():
            source.model.pos_embed.normal_()
        encoder.load_state_dict(source.state_dict())

        encoder.set_export_shape((200, 200))

        expected = resample_abs_pos_embed(
            source.model.pos_embed.detach(), new_size=(10, 10), old_size=(12, 12), num_prefix_tokens=1
        )
        assert torch.equal(encoder.model.pos_embed.detach(), expected)

    def test_export_attention_without_fused_attn_rejects_causal_masks(self) -> None:
        """The explicit softmax path has no causal mask, so asking for one fails instead of attending to the future."""
        attn = _encoder().model.blocks[0].attn
        attn.fused_attn = False
        x = torch.randn(1, 4, attn.qkv.in_features)

        with pytest.raises(NotImplementedError, match="is_causal"):
            _export_attention_forward(attn, x, is_causal=True)

    @pytest.mark.parametrize(
        ("kwargs", "rotate_half"),
        [
            pytest.param({"rope": None}, False, id="missing-rope"),
            pytest.param(
                {"rope": torch.randn(4, 8), "attn_mask": torch.ones(4, 4, dtype=torch.bool)}, False, id="mask"
            ),
            pytest.param({"rope": torch.randn(4, 8), "is_causal": True}, False, id="causal"),
            pytest.param({"rope": torch.randn(4, 8)}, True, id="rotate-half"),
        ],
    )
    def test_compact_cpu_attention_rejects_unsupported_rotary_configurations(
        self, kwargs: dict, rotate_half: bool
    ) -> None:
        """The compact CPU export fuses one rotary layout only; anything else fails instead of exporting wrong math."""
        attn = _encoder().model.blocks[0].attn
        attn.rotate_half = rotate_half
        x = torch.randn(1, 4, attn.qkv.in_features)

        token = _CPU_EXPORT.set(True)
        try:
            with pytest.raises(ValueError, match="Unsupported PE rotary attention configuration"):
                _export_attention_forward(attn, x, **kwargs)
        finally:
            _CPU_EXPORT.reset(token)

    def test_export_keeps_timm_attention_for_blocks_it_cannot_reproduce(self, caplog: pytest.LogCaptureFixture) -> None:
        """A block the export attention cannot reproduce keeps timm's forward and the export says so."""
        encoder = _encoder()
        encoder.model.blocks[0].attn.num_prefix_tokens = 1

        with caplog.at_level("WARNING"):
            encoder.export()

        assert "forward" not in encoder.model.blocks[0].attn.__dict__
        assert all("forward" in block.attn.__dict__ for block in encoder.model.blocks[1:])
        assert "1 of 12" in caplog.text

    @pytest.mark.parametrize(
        "disable_half_layout",
        [
            pytest.param(_subclass_the_first_attention, id="unsupported-block"),
            pytest.param(_rotate_half_in_the_first_block, id="rotate-half"),
            pytest.param(_q_norm_in_the_first_block, id="q-norm"),
            pytest.param(_k_norm_in_the_first_block, id="k-norm"),
        ],
    )
    def test_export_without_the_half_rope_layout_matches_eager(
        self, disable_half_layout: Callable[[PECoreEncoder], None]
    ) -> None:
        """A block the half RoPE layout cannot serve keeps every block interleaved, and the export still matches eager.

        Each case breaks one condition of the layout's gate in the first block only: a block left on timm's forward
        would rotate against a re-ordered table, a ``rotate_half`` block already uses another layout, and a per-channel
        q/k norm would see permuted channels. Every case breaks parity when the half layout is forced on regardless.
        """
        encoder = _encoder(patch_size=20, num_windows=2, grid=8).eval()
        disable_half_layout(encoder)
        images = torch.randn(1, 3, 160, 160)
        with torch.no_grad():
            eager = encoder(images)

        encoder.export()
        with torch.no_grad():
            exported = encoder(images)

        assert all(block.attn.half_rope_rows is None for block in encoder.model.blocks)
        _assert_export_matches_eager(eager, exported)

    def test_malformed_pos_embed_checkpoint_is_not_resampled(self) -> None:
        """A pos_embed whose patch count is not a square grid is passed through and fails as a plain size mismatch."""
        encoder = _encoder()
        state = encoder.state_dict()
        state["model.pos_embed"] = torch.zeros(1, 1 + 7, 192)

        with pytest.raises(RuntimeError, match=r"size mismatch.*pos_embed"):
            encoder.load_state_dict(state)

    def test_clip_head_keys_are_ignored(self) -> None:
        """Checkpoints that still carry PE-CLIP's attention-pool head load strictly."""
        encoder = _encoder()
        state = encoder.state_dict()
        state["model.attn_pool.latent"] = torch.zeros(1, 1, 192)
        state["model.head.weight"] = torch.zeros(512, 192)

        encoder.load_state_dict(state, strict=True)

    def test_other_patch_size_checkpoint_raises_a_clear_error(self) -> None:
        state = _encoder(patch_size=20, grid=8).state_dict()

        with pytest.raises(ValueError, match=r"patch_size=20.*patch_size=16"):
            _encoder(patch_size=16, grid=8).load_state_dict(state)

    def test_gradient_checkpointing_matches_plain_backward(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import rfdetr_plus.models.pe_core as pe_core

        torch.manual_seed(0)
        plain = _encoder(patch_size=20, num_windows=2, grid=8).train()
        checkpointed = _encoder(patch_size=20, num_windows=2, grid=8, gradient_checkpointing=True).train()
        checkpointed.load_state_dict(plain.state_dict())
        images = torch.randn(1, 3, 160, 160)
        calls = []
        original_checkpoint = pe_core.checkpoint
        monkeypatch.setattr(pe_core, "checkpoint", lambda *a, **k: calls.append(1) or original_checkpoint(*a, **k))

        for encoder in (plain, checkpointed):
            sum(f.square().sum() for f in encoder(images)).backward()

        assert len(calls) == len(checkpointed.model.blocks)  # only the checkpointed encoder, once per block

        for (name, a), (_, b) in zip(plain.named_parameters(), checkpointed.named_parameters()):
            assert (a.grad is None) == (b.grad is None), name
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0, msg=name)


class TestPELayerDecay:
    """Layer-wise learning-rate and weight-decay rules for PE-Core-T parameter names."""

    @pytest.mark.parametrize(
        ("name", "layer_id"),
        [
            pytest.param("backbone.0.encoder.model.pos_embed", 0, id="pos_embed"),
            pytest.param("backbone.0.encoder.model.patch_embed.proj.weight", 0, id="patch_embed"),
            pytest.param("backbone.0.encoder.model.cls_token", 0, id="cls_token"),
            pytest.param("backbone.0.encoder.model.reg_token", 0, id="reg_token"),
            pytest.param("backbone.0.encoder.model.blocks.3.residual.weight", 14, id="residual-skips-the-block-rule"),
            pytest.param("backbone.0.encoder.model.blocks.0.attn.qkv.weight", 1, id="block-0"),
            pytest.param("backbone.0.encoder.model.blocks.11.mlp.fc2.bias", 12, id="block-11"),
            pytest.param("backbone.0.encoder.model.norm.weight", 14, id="final-norm"),
            pytest.param("backbone.0.encoder.model.norm_pre.weight", 14, id="pre-norm"),
        ],
    )
    def test_lr_decay_rate(self, name: str, layer_id: int) -> None:
        assert get_pe_lr_decay_rate(name, lr_decay_rate=0.8, num_layers=13) == pytest.approx(0.8 ** (14 - layer_id))

    @pytest.mark.parametrize(
        ("name", "rate"),
        [
            pytest.param("backbone.0.encoder.model.pos_embed", 0.0, id="pos_embed"),
            pytest.param("backbone.0.encoder.model.patch_embed.proj.weight", 0.0, id="patch_embed"),
            pytest.param("backbone.0.encoder.model.cls_token", 0.0, id="cls_token"),
            pytest.param("backbone.0.encoder.model.reg_token", 0.0, id="reg_token"),
            pytest.param("backbone.0.encoder.model.blocks.3.attn.qkv.bias", 0.0, id="bias"),
            pytest.param("backbone.0.encoder.model.blocks.3.norm1.weight", 0.0, id="norm"),
            pytest.param("backbone.0.encoder.model.blocks.3.attn.qkv.weight", 1.0, id="weight"),
        ],
    )
    def test_weight_decay_rate(self, name: str, rate: float) -> None:
        assert get_pe_weight_decay_rate(name) == rate


class TestPECoreBackbone:
    """Registration with rfdetr and the backbone's optimizer parameter groups."""

    @pytest.fixture
    def backbone(self) -> PECoreBackbone:
        joiner = build_backbone(
            encoder=PE_CORE_T_ENCODER,
            vit_encoder_num_layers=12,
            pretrained_encoder=None,
            window_block_indexes=None,
            drop_path=0.0,
            out_channels=128,
            out_feature_indexes=_OUT_FEATURE_INDEXES,
            projector_scale=["P4"],
            use_cls_token=False,
            hidden_dim=128,
            position_embedding="sine",
            freeze_encoder=False,
            layer_norm=True,
            target_shape=(160, 160),
            rms_norm=False,
            backbone_lora=False,
            force_no_pretrain=False,
            gradient_checkpointing=False,
            load_dinov2_weights=False,
            patch_size=20,
            num_windows=2,
            positional_encoding_size=8,
        )
        return joiner[0]

    def test_registered_for_the_pe_core_t_encoder(self, backbone: PECoreBackbone) -> None:
        assert type(backbone) is PECoreBackbone
        assert isinstance(backbone.encoder, PECoreEncoder)

    def test_param_groups_follow_pe_rules(self, backbone: PECoreBackbone) -> None:
        args = Namespace(
            out_feature_indexes=_OUT_FEATURE_INDEXES,
            lr_encoder=1.5e-4,
            lr_vit_layer_decay=0.8,
            lr_component_decay=0.7,
            weight_decay=1e-4,
        )

        groups = backbone.get_named_param_lr_pairs(args, prefix="backbone.0")

        encoder_params = {f"backbone.0.{n}" for n, _ in backbone.named_parameters() if n.startswith("encoder.")}
        assert set(groups) == encoder_params
        num_layers = _OUT_FEATURE_INDEXES[-1] + 2
        for name, group in groups.items():
            expected_lr = 1.5e-4 * get_pe_lr_decay_rate(name, 0.8, num_layers) * 0.7**2
            assert group["lr"] == pytest.approx(expected_lr, rel=0, abs=0), name
            assert group["weight_decay"] == 1e-4 * get_pe_weight_decay_rate(name), name
        blocks_0 = groups["backbone.0.encoder.model.blocks.0.attn.qkv.weight"]
        assert blocks_0["lr"] == pytest.approx(1.5e-4 * 0.8**13 * 0.49)

    def test_layer_count_follows_the_encoders_normalised_indexes(self, backbone: PECoreBackbone) -> None:
        """Unsorted ``args.out_feature_indexes`` must not shift the layer-wise decay: the encoder's own list decides."""
        args = Namespace(
            out_feature_indexes=[11, 2],
            lr_encoder=1.5e-4,
            lr_vit_layer_decay=0.8,
            lr_component_decay=0.7,
            weight_decay=1e-4,
        )

        groups = backbone.get_named_param_lr_pairs(args, prefix="backbone.0")

        assert groups["backbone.0.encoder.model.blocks.0.attn.qkv.weight"]["lr"] == pytest.approx(
            1.5e-4 * 0.8**13 * 0.49
        )

    def test_build_encoder_ignores_unknown_keywords(self, backbone: PECoreBackbone) -> None:
        """Keywords rfdetr adds to the encoder hook later are accepted and ignored instead of raising ``TypeError``."""
        encoder = backbone._build_encoder("pe_core_t", **_BUILD_KWARGS, future_hook_option=True)

        assert isinstance(encoder, PECoreEncoder)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            pytest.param({"out_feature_indexes": []}, "must be non-empty", id="empty-out-feature-indexes"),
            pytest.param({"out_feature_indexes": None}, "must be non-empty", id="missing-out-feature-indexes"),
            pytest.param({"window_block_indexes": [0]}, "window_block_indexes is not supported", id="window-blocks"),
        ],
    )
    def test_build_encoder_rejects_unsupported_arguments(
        self, backbone: PECoreBackbone, overrides: dict, message: str
    ) -> None:
        """The hook's two unsupported inputs are rejected with a message naming the argument."""
        with pytest.raises(ValueError, match=message):
            backbone._build_encoder("pe_core_t", **{**_BUILD_KWARGS, **overrides})

    def test_frozen_encoder_params_are_excluded(self) -> None:
        backbone = PECoreBackbone(
            PE_CORE_T_ENCODER,
            out_channels=128,
            out_feature_indexes=_OUT_FEATURE_INDEXES,
            projector_scale=["P4"],
            freeze_encoder=True,
            layer_norm=True,
            target_shape=(160, 160),
            load_dinov2_weights=False,
            patch_size=20,
            num_windows=2,
            positional_encoding_size=8,
        )
        args = Namespace(
            out_feature_indexes=_OUT_FEATURE_INDEXES,
            lr_encoder=1.5e-4,
            lr_vit_layer_decay=0.8,
            lr_component_decay=0.7,
            weight_decay=1e-4,
        )

        assert backbone.get_named_param_lr_pairs(args) == {}
