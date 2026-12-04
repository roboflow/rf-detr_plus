# ------------------------------------------------------------------------
# RF-DETR+
# Copyright (c) 2026 Roboflow, Inc. All Rights Reserved.
# Licensed under the Platform Model License 1.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests of the COCO val2017 content check in ``tests._coco``."""

from pathlib import Path

import pytest

from tests._coco import COCO_VAL_URLS, check_coco_val


@pytest.mark.parametrize("name", ["val2017", "annotations"])
def test_coco_sources_use_https(name: str) -> None:
    assert COCO_VAL_URLS[name].startswith("https://")


def test_content_check_rejects_a_copy_that_differs_from_the_published_one(tmp_path: Path) -> None:
    images_root = tmp_path / "val2017"
    images_root.mkdir()
    (images_root / "000000000139.jpg").write_bytes(b"truncated")
    annotations = tmp_path / "instances_val2017.json"
    annotations.write_text("{}")

    with pytest.raises(RuntimeError, match="does not match COCO val2017"):
        check_coco_val(images_root, annotations)
