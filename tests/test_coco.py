# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests of the COCO val2017 content check in ``tests._coco``."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from tests import _coco

_IMAGES = ("000000000139.jpg", "000000000285.jpg")


@pytest.fixture
def coco_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A two-image stand-in copy with its own digests pinned, so a test can damage exactly one part of it."""
    images_root = tmp_path / "val2017"
    images_root.mkdir()
    for name in _IMAGES:
        (images_root / name).write_bytes(name.encode())
    annotations = tmp_path / "instances_val2017.json"
    annotations.write_bytes(b"{}")
    monkeypatch.setattr(_coco, "_ANNOTATIONS_SHA256", hashlib.sha256(b"{}").hexdigest())
    monkeypatch.setattr(_coco, "_IMAGES_SHA256", _coco.images_sha256(images_root))
    return images_root, annotations


def _truncate_an_image(images_root: Path) -> None:
    (images_root / _IMAGES[0]).write_bytes(b"")


def _lose_an_image(images_root: Path) -> None:
    (images_root / _IMAGES[0]).unlink()


def test_content_check_accepts_a_matching_copy(coco_copy: tuple[Path, Path]) -> None:
    _coco.check_coco_val(*coco_copy)


@pytest.mark.parametrize(
    "damage",
    [pytest.param(_truncate_an_image, id="truncated-image"), pytest.param(_lose_an_image, id="missing-image")],
)
def test_content_check_rejects_damaged_images(coco_copy: tuple[Path, Path], damage: Callable[[Path], None]) -> None:
    images_root, annotations = coco_copy
    damage(images_root)

    with pytest.raises(RuntimeError, match="val2017 does not match"):
        _coco.check_coco_val(images_root, annotations)


def test_content_check_rejects_changed_annotations(coco_copy: tuple[Path, Path]) -> None:
    images_root, annotations = coco_copy
    annotations.write_bytes(b"[]")

    with pytest.raises(RuntimeError, match=r"instances_val2017\.json does not match"):
        _coco.check_coco_val(images_root, annotations)
