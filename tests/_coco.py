# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Sources and content checks of the COCO val2017 copy the accuracy tests score on."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

#: COCO val2017 over HTTPS. ``rfdetr``'s own defaults are plain HTTP, and ``images.cocodataset.org`` presents no
#: certificate for its name, so these use the path-style URL of the same S3 bucket.
COCO_VAL_URLS = {
    "val2017": "https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip",
    "annotations": "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

#: SHA-256 of ``instances_val2017.json``.
_ANNOTATIONS_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"

#: SHA-256 over all val2017 images, as :func:`images_sha256` computes it.
_IMAGES_SHA256 = "05333c5b6eb62849d31aa59356cac8c28bf0647f58fb758dbf786f68a1a2bdc7"


def images_sha256(images_root: Path) -> str:
    """SHA-256 over the name and SHA-256 of every ``.jpg`` in *images_root*, in name order."""
    total = hashlib.sha256()
    for path in sorted(images_root.glob("*.jpg")):
        total.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


def _mismatch(path: Path) -> RuntimeError:
    return RuntimeError(f"{path} does not match COCO val2017; delete it and rerun to download again.")


def _check_images(images_root: Path) -> None:
    if images_sha256(images_root) != _IMAGES_SHA256:
        raise _mismatch(images_root)


def _check_annotations(annotations_path: Path) -> None:
    if hashlib.sha256(annotations_path.read_bytes()).hexdigest() != _ANNOTATIONS_SHA256:
        raise _mismatch(annotations_path)


def check_coco_val(images_root: Path, annotations_path: Path) -> None:
    """Reject a COCO val2017 copy that differs from the published one, such as a partial extraction.

    Args:
        images_root: Directory holding the val2017 images.
        annotations_path: The ``instances_val2017.json`` file.

    Raises:
        RuntimeError: Naming the path whose content does not match its pinned digest.
    """
    _check_annotations(annotations_path)
    _check_images(images_root)


def fetch_coco_val(data_dir: Path, download: Callable[[str, Path], None]) -> tuple[Path, Path]:
    """Return the checked val2017 copy under *data_dir*, fetching a missing part through a private staging directory.

    An archive is extracted away from *data_dir*, and only the files that passed the content check are moved into it, so
    an unexpected archive member never reaches the shared cache.

    Args:
        data_dir: Shared data directory.
        download: Downloads the archive at a URL and extracts it into a directory.

    Returns:
        Tuple containing the images root directory and annotations file path.

    Raises:
        RuntimeError: If a downloaded or an already present part does not match its pinned digest.
    """
    images_root = data_dir / "val2017"
    annotations_path = data_dir / "annotations" / "instances_val2017.json"
    data_dir.mkdir(parents=True, exist_ok=True)
    if not images_root.exists():
        with TemporaryDirectory(dir=data_dir) as staging:
            download(COCO_VAL_URLS["val2017"], Path(staging))
            extracted = Path(staging) / "val2017"
            _check_images(extracted)
            verified = Path(staging) / "verified"
            verified.mkdir()
            for image in extracted.glob("*.jpg"):
                image.rename(verified / image.name)
            verified.rename(images_root)
    if not annotations_path.exists():
        with TemporaryDirectory(dir=data_dir) as staging:
            download(COCO_VAL_URLS["annotations"], Path(staging))
            extracted = Path(staging) / "annotations" / annotations_path.name
            _check_annotations(extracted)
            annotations_path.parent.mkdir(exist_ok=True)
            extracted.rename(annotations_path)
    check_coco_val(images_root, annotations_path)
    return images_root, annotations_path
