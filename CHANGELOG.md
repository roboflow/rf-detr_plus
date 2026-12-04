# Changelog

## Unreleased

-

## 1.3.1 — 2026-12-04

### Changed

- Faster `export()` graphs for `RFDETRAtto`, `RFDETRFemto` and `RFDETRPico`. ([#89](https://github.com/roboflow/rf-detr_plus/pull/89), [#90](https://github.com/roboflow/rf-detr_plus/pull/90))
    - The PE-Core-T encoder attention now applies RoPE to contiguous channel halves instead of timm's interleaved stride-2 slices. The q/k channel order is folded into the weight of a stock `nn.Linear` qkv and into the RoPE table, and the rotate-half sign into the sin table, so the exported encoder has no stride-2 `Slice` and no `Neg`.
    - A qkv that export does not recognise as a stock `nn.Linear` call (for example one with unmerged LoRA adapters, a forward hook or a replaced `forward`) runs as is and gathers its output at run time instead, with a warning.
    - Monkeypatching `nn.Linear` or other `torch` internals on the class is unsupported: export detects some such patches on a best-effort basis, and a missed one may be left out of the exported graph.
    - Outputs equal the previous export up to fp32 rounding.
    - Reported for Femto and Pico: COCO AP unchanged; 2.6x and 2.2x faster on a Snapdragon NPU (QNN HTP), 1.2-1.6x faster on ONNX Runtime CPU on phone and Mac (no material change on Raspberry Pi 5), up to 2.4x faster on ONNX Runtime's CoreML EP (CPU and GPU units) and unchanged to 4% faster on TensorRT. Atto gains less (1.09x on the Snapdragon NPU).
    - After `export()`, `PECoreEncoder.rope_for_grid` returns its rows in the new channel order.
    - Checkpoints, training, eager inference without `export()` and `export_cpu_onnx()` are unchanged.

### Fixed

- The `Homepage` link in the package metadata, and the license, install-from-git and new-issue links in the README, pointed to `roboflow/rf-detr-plus`, which returns 404. They now point to `roboflow/rf-detr_plus`. ([#90](https://github.com/roboflow/rf-detr_plus/pull/90))

## 1.3.0 — 2026-11-18

### Added

- `export_cpu_onnx()` on `RFDETRAtto`, `RFDETRFemto` and `RFDETRPico`: opt-in compact ONNX export for CPU inference, with an optional strict `size_limit_bytes` budget for the exported file. It needs the new optional `onnx` extra (`pip install "rfdetr_plus[onnx]"`). ([#83](https://github.com/roboflow/rf-detr_plus/pull/83))

## 1.2.0 — 2026-11-09

### Added

- `RFDETRAtto`, `RFDETRFemto` and `RFDETRPico`: real-time detection models with a Meta Perception Encoder PE-Core-T backbone (`timm` `vit_pe_core_tiny_patch16_384`) and architectures selected by neural architecture search. They use the standard `rfdetr` training, inference and export APIs. ([#68](https://github.com/roboflow/rf-detr_plus/pull/68))
    - Atto at 380x380 (one attention window, no decoder layers).
    - Femto at 384x384 (two windows, two decoder layers).
    - Pico at 560x560 (two windows, three decoder layers).
- `rfdetr_plus.models.pe_core`: the PE-Core-T encoder and backbone, registered with `rfdetr` as `ModelConfig.encoder="pe_core_t"`. ([#68](https://github.com/roboflow/rf-detr_plus/pull/68))

### Changed

- Minimum `rfdetr` dependency raised from `1.8.0` to `1.12.0` for its backbone registry, `ModelConfig.dim_feedforward` and export-shape hook; `timm>=1.0.27,<2` added for the PE-Core-T trunk. ([#68](https://github.com/roboflow/rf-detr_plus/pull/68))
- XLarge and 2XLarge weights download from `https://repo.roboflow.com/rfdetr`, a CDN in front of the same files, instead of `https://storage.googleapis.com/rfdetr`. Object paths and MD5 hashes are unchanged, so weights already in the cache are not downloaded again. A network that only allows listed hosts needs to allow `repo.roboflow.com`; the old URLs keep working for earlier releases. ([#70](https://github.com/roboflow/rf-detr_plus/pull/70))

## 1.1.0 — 2026-09-22

### Changed

- Minimum `rfdetr` dependency raised from `1.6.0` to `1.8.0`, ensuring compatibility with upstream `compile`/`cuda_graphs` support; docs gain compile version-gating guidance (`compile=True` is a no-op below rfdetr 1.10.0, and not `multi_scale`-safe until 1.10.1). ([#38](https://github.com/roboflow/rf-detr_plus/pull/38), [#64](https://github.com/roboflow/rf-detr_plus/pull/64))
- Config resolution moved from `get_model_config()`/`get_train_config()` method overrides to the `_model_config_class` class attribute — internal simplification, no observable behavior change (constructor overrides still resolve correctly by inheritance; base `RFDETR` already declared the same attribute at class level, so `from_checkpoint()`'s config-field filtering is unaffected). ([#64](https://github.com/roboflow/rf-detr_plus/pull/64))

### Fixed

- No-download construction restored: `pretrain_weights=None` now builds architecture without fetching weights on both Plus configs (previously failed pydantic validation, since `pretrain_weights` was narrowed to `str`). ([#64](https://github.com/roboflow/rf-detr_plus/pull/64))

## 1.0.2 — 2026-04-08

### Fixed

- Updated minimum `rfdetr` dependency from `1.4.3` to `1.6.0` and fixed deprecated import paths for compatibility with rfdetr 1.6+. ([#15](https://github.com/roboflow/rf-detr_plus/pull/15))

## 1.0.1 — 2026-02-19

### Changed

- Refactored model assets structure for `rfdetr` 1.4.3+ compatibility. ([#6](https://github.com/roboflow/rf-detr_plus/pull/6))

## 1.0.0 — 2026-02-11

Initial release. RF-DETR's XLarge and 2XLarge models split out of the core `rfdetr` package into this dedicated `rfdetr_plus` package — high-accuracy models using a DINOv2 backbone, licensed under the Platform Model License 1.0 (PML-1.0), distinct from `rfdetr`'s Apache-2.0 core (Nano/Small/Medium/Large).

### Added

- `RFDETRXLarge`, `RFDETR2XLarge` model classes, moved from `rfdetr` core.
- Explicit license acceptance required to construct Plus models: `accept_platform_model_license=True`.
