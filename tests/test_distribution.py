"""发布版不依赖原始截图，使用合成输入验证识别特征和加载路径。"""
from pathlib import Path

import cv2
import numpy as np

from jccbrain.vision.eye import augments, phase, shop
from jccbrain.vision.eye.descriptor import describe
from jccbrain.vision.eye.items import ItemCatalog, ItemReader


def test_bundled_features_are_not_pixel_crops(tmp_path):
    root = Path(phase.__file__).parent
    for name in ('phase_scenes', 'phase_icons', 'shop_item_frame', 'extra_icons'):
        with np.load(root / (name + '.npz'), allow_pickle=False) as data:
            for key in data.files:
                if key == 'names':
                    continue
                a = data[key]
                assert a.ndim <= 2 and a.dtype.kind == 'f' and np.isfinite(a).all()
                assert a.shape[-1] <= (192 if key == 'cursor' else 128)
    assert len(shop._item_frame_templates()) == 3
    reader = ItemReader(ItemCatalog('18_S19', [], tmp_path))
    assert len(reader.extra_loaded) == 2
    assert np.isfinite(reader.extra_matrix @ describe(np.zeros(768, np.float32))).all()


def test_batch_projection_matches_individual_features():
    batch = np.random.default_rng(7).normal(size=(5, 768)).astype(np.float32)
    assert np.allclose(describe(batch), np.stack([describe(row) for row in batch]))
    assert not np.any(describe(np.zeros(768, np.float32)))


def test_empty_and_synthetic_round_markers():
    cell = np.zeros((32, 32, 3), np.uint8)
    assert not phase._portrait(cell)
    cv2.circle(cell, (16, 16), 11, (205, 212, 220), -1)
    assert phase._portrait(cell)
    img = np.zeros((1136, 1774, 3), np.uint8)
    assert augments.spectate_score(img) < .60
    img[135:154, 1710:1741] = augments.eye_template()
    assert augments.spectate_score(img) >= .60
