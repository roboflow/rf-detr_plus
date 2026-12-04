# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Sources and content checks of the COCO val2017 copy the accuracy tests score on."""

from __future__ import annotations

import hashlib
from pathlib import Path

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


def check_coco_val(images_root: Path, annotations_path: Path) -> None:
    """Reject a COCO val2017 copy that differs from the published one, such as a partial extraction.

    Args:
        images_root: Directory holding the val2017 images.
        annotations_path: The ``instances_val2017.json`` file.

    Raises:
        RuntimeError: Naming the path whose content does not match its pinned digest.
    """
    if hashlib.sha256(annotations_path.read_bytes()).hexdigest() != _ANNOTATIONS_SHA256:
        raise RuntimeError(f"{annotations_path} does not match COCO val2017; delete it and rerun to download again.")
    if images_sha256(images_root) != _IMAGES_SHA256:
        raise RuntimeError(f"{images_root} does not match COCO val2017; delete it and rerun to download again.")
