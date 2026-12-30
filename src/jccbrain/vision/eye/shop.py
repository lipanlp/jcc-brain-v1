"""商店小图标的形状检测；不依赖 OCR，也不读取持有英雄来猜可升星状态。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from jccbrain.vision.eye.descriptor import describe

from jccbrain.vision.eye.image import Region, crop


@lru_cache(maxsize=1)
def _item_frame_templates():
    path = Path(__file__).with_name("shop_item_frame.npz")
    if not path.is_file():
        return ()
    with np.load(path, allow_pickle=False) as data:
        return ((3, 20, 34, 11, data["left"]), (140, 30, 30, 15, data["right"]),
                (96, 119, 7, 42, data["bottom"]))


def has_item_frame(img: np.ndarray, name_cell: Region) -> bool:
    """道具卡的两侧藤框及底边。三处都吻合才认，图案来自 0021.jpg 第五格的铜汤匙。"""
    patches = _item_frame_templates()
    card = crop(img, Region(name_cell.x, name_cell.y - .118, name_cell.w, .156))
    if not patches or card is None or min(card.shape[:2]) < 32:
        return False
    card = cv2.resize(card, (160, 128), interpolation=cv2.INTER_AREA)
    for x, y, h, w, feature in patches:
        area = card[max(0, y - 5):y + h + 5, max(0, x - 5):x + w + 5]
        windows = np.lib.stride_tricks.sliding_window_view(area, (h, w), axis=(0, 1))
        cells = windows.transpose(0, 1, 3, 4, 2).reshape(-1, h * w, 3).astype(np.float32)
        cells -= cells.mean(axis=1, keepdims=True)
        if (describe(cells.reshape(len(cells), -1)) @ feature).max() < .86:
            return False
    return True


def upgrade_region(card_name: Region) -> Region:
    """相对卡名格定位左上角星标；1774×1136 下裁剪约 69×31，双星间距约 16px。"""
    return Region(card_name.x + .006, card_name.y - .115, .038, .026)


# 五角星几何轮廓，不是从某张截图复制的亮度模板。ROI 按窗口比例裁剪，再归一化；
# 1774×1136 实测 17 个双星格的双星最低相关度 0.836，118 个非双星格最高 0.395。
# 取 0.65，避免亮度阈值漏掉 0057/0075 的暗星，也排除背景和羁绊图案。
STAR_SCORE = .65
_star = np.zeros((13, 13), np.uint8)
cv2.fillPoly(_star, [np.array([[6, 0], [8, 4], [12, 4], [9, 7], [10, 12],
                             [6, 9], [2, 12], [3, 7], [0, 4], [4, 4]], np.int32)], 255)
_star = cv2.GaussianBlur(_star, (3, 3), .5)


def upgrade_stars(patch: np.ndarray | None) -> int | None:
    """确认相邻的两个/三个五角星返回星数；无标记、单星或看不清时返回 None。"""
    if patch is None or not patch.size:
        return None
    # 固定的是归一化图上的几何比例；实际像素区域随窗口宽高缩放。
    normalized = cv2.resize(patch, (69, 31), interpolation=cv2.INTER_AREA)
    response = cv2.matchTemplate(normalized[..., :3].min(axis=2), _star, cv2.TM_CCOEFF_NORMED)
    n, labels = cv2.connectedComponents((response >= STAR_SCORE).astype(np.uint8), connectivity=8)
    positions = set()
    for label in range(1, n):
        y, x = np.unravel_index(np.where(labels == label, response, -1).argmax(), response.shape)
        # 归一化 ROI 上星形左上角实测 x=3~5 / 19~21，y=5~7，留少量抗锯齿余量。
        if 4 <= y < 10:
            if 2 <= x < 9:
                positions.add(0)
            elif 18 <= x < 25:
                positions.add(1)
            elif 34 <= x < 41:
                positions.add(2)
    # 三星目前只有合成排版回归；识别第三颗，避免把它截断成双星。
    return len(positions) if {0, 1} <= positions else None


LOCK_REGION = Region(.83, .775, .05, .045)


def shop_locked(patch: np.ndarray | None) -> bool | None:
    """锁按钮裁剪 → 锁定/未锁/无法判断。暂不接入状态输出：真实样本只有未锁图标。"""
    if patch is None or not patch.size:
        return None
    normalized = cv2.resize(patch, (90, 52), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    # 1774×1136 未锁图标：金色主体约 18×24/240px，HSV 的 5%~95% 分位
    # H=19~33、S=42~108、V=88~187。边框不在中心主体内；范围留出抗锯齿余量。
    mask = cv2.inRange(hsv, (10, 35, 75), (40, 255, 255))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for label in range(1, n):
        x, y, w, h, _area = stats[label]
        if not (.1 <= w / 90 <= .4 and .3 <= h / 52 <= .8 and .3 <= (x + w / 2) / 90 <= .7):
            continue
        icon = (labels[y:y + h, x:x + w] == label).astype(np.uint8)
        contours, hierarchy = cv2.findContours(icon, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = []
        for contour, entry in zip(contours, hierarchy[0]):
            if entry[3] < 0 or cv2.contourArea(contour) < .02 * w * h:
                continue
            _hx, hy, _hw, hh = cv2.boundingRect(contour)
            holes.append((hy + hh / 2) / h)
        # 下半部钥匙孔确认主体；上半部有闭环才是闭合锁梁。真实未锁钥匙孔中心为 0.65h；
        # 合成闭锁的梁孔中心 <0.4h。没有真实闭锁样本，不能把合成验证当作实机验收。
        if any(cy > .5 for cy in holes):
            return any(cy <= .5 for cy in holes)
    return None


# 卡名格字形缓存：同一英雄换到别的格子、别的商店，白字字形（裁到自身外框）几乎不变。
# var/sessions 671 帧 + 标准集 47 帧共 2595 个商店格实测：同名 94% 在 0.10 内，
# 33 个不同英雄两两最小差异 0.58；只缓存词典精确命中的卡名。
GLYPH_WHITE = 150
GLYPH_TOL = 0.10


def name_glyph(cell: np.ndarray | None) -> np.ndarray | None:
    """近白字形掩码裁到外框；白字太少（空格、暗卡）返回 None。"""
    if cell is None or not cell.size:
        return None
    mask = cv2.inRange(cell[..., :3], (GLYPH_WHITE + 1,) * 3, (255,) * 3)
    if cv2.countNonZero(mask) < 20:
        return None
    x, y, w, h = cv2.boundingRect(mask)
    return mask[y:y + h, x:x + w].astype(bool)


def glyph_distance(a: np.ndarray, b: np.ndarray) -> float:
    if abs(a.shape[0] - b.shape[0]) > 2 or abs(a.shape[1] - b.shape[1]) > 3:
        return 1.0
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    pixels_a, pixels_b = np.count_nonzero(a), np.count_nonzero(b)
    shared = np.count_nonzero(a[:h, :w] & b[:h, :w])
    return (pixels_a + pixels_b - 2 * shared) / max(pixels_a, pixels_b, 1)


class GlyphCache:
    """卡名字形 → 上次 OCR 的行；命中即跳过文字检测和识别。"""

    def __init__(self, size: int = 160):
        self.size = size
        self.entries: list[tuple[np.ndarray, list]] = []

    def get(self, glyph: np.ndarray | None):
        if glyph is None:
            return None
        best = None
        for k, (g, lines) in enumerate(self.entries):
            d = glyph_distance(g, glyph)
            if d < GLYPH_TOL and (best is None or d < best[0]):
                best = (d, k, lines)
                if d == 0:
                    break
        if best is None:
            return None
        self.entries.append(self.entries.pop(best[1]))      # 最近用过的放末尾
        return best[2]

    def put(self, glyph: np.ndarray | None, lines: list) -> None:
        if glyph is None or self.get(glyph) is not None:
            return
        self.entries.append((glyph, lines))
        del self.entries[:-self.size]

    def clear(self) -> None:
        self.entries.clear()
