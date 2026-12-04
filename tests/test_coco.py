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
from pytest_mock import MockerFixture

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


def _change_present_annotations(images_root: Path) -> None:
    (images_root.parent / "annotations" / "instances_val2017.json").write_bytes(b"[]")


def _as_data_dir(images_root: Path, annotations: Path) -> Path:
    """Move the stand-in annotations to where a present copy keeps them, and return that copy's data directory."""
    present = annotations.parent / "annotations"
    present.mkdir()
    annotations.rename(present / annotations.name)
    return images_root.parent


def test_content_check_accepts_matching_copy(coco_copy: tuple[Path, Path]) -> None:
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


def _publisher(images_root: Path, annotations: Path) -> Callable[[str, Path], None]:
    """A download stand-in whose archives hold the given copy plus members nobody asked for."""

    def download(url: str, destination: Path) -> None:
        if url == _coco.COCO_VAL_URLS["val2017"]:
            (destination / "val2017").mkdir()
            for image in images_root.glob("*.jpg"):
                (destination / "val2017" / image.name).write_bytes(image.read_bytes())
            (destination / "val2017" / "planted.txt").write_text("planted")
        else:
            (destination / "annotations").mkdir()
            (destination / "annotations" / annotations.name).write_bytes(annotations.read_bytes())
            (destination / "annotations" / "captions_val2017.json").write_text("{}")
        (destination / "planted.txt").write_text("planted")

    return download


def _files(root: Path) -> set[str]:
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


def test_fetch_publishes_only_verified_files(coco_copy: tuple[Path, Path], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"

    _coco.fetch_coco_val(data_dir, _publisher(*coco_copy))

    assert _files(data_dir) == {*(f"val2017/{name}" for name in _IMAGES), "annotations/instances_val2017.json"}


def test_fetch_publishes_nothing_on_differing_download(coco_copy: tuple[Path, Path], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _truncate_an_image(coco_copy[0])

    with pytest.raises(RuntimeError, match="val2017 does not match"):
        _coco.fetch_coco_val(data_dir, _publisher(*coco_copy))

    assert not list(data_dir.iterdir())


def test_fetch_withholds_differing_annotations(coco_copy: tuple[Path, Path], tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    coco_copy[1].write_bytes(b"[]")

    with pytest.raises(RuntimeError, match=r"instances_val2017\.json does not match"):
        _coco.fetch_coco_val(data_dir, _publisher(*coco_copy))

    assert _files(data_dir) == {f"val2017/{name}" for name in _IMAGES}


def test_fetch_reuses_present_copy_without_downloading(coco_copy: tuple[Path, Path], mocker: MockerFixture) -> None:
    download = mocker.Mock()

    _coco.fetch_coco_val(_as_data_dir(*coco_copy), download)

    download.assert_not_called()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        pytest.param(_truncate_an_image, "val2017 does not match", id="truncated-image"),
        pytest.param(_change_present_annotations, r"instances_val2017\.json does not match", id="changed-annotations"),
    ],
)
def test_fetch_rejects_damaged_present_copy(
    coco_copy: tuple[Path, Path], damage: Callable[[Path], None], message: str, mocker: MockerFixture
) -> None:
    download = mocker.Mock()
    data_dir = _as_data_dir(*coco_copy)
    damage(coco_copy[0])

    with pytest.raises(RuntimeError, match=message):
        _coco.fetch_coco_val(data_dir, download)

    download.assert_not_called()
