"""纯 Python 视觉模块：文字后处理、颜色判断、血条检测、图库，以及用真实截图做的端到端回归。"""
import json
import sys
from pathlib import Path

import numpy as np
from sample_data import samples
import pytest

from jccbrain.vision.eye.digits import read_digits, read_number_line
from jccbrain.vision.eye.image import cost_from_color, thumb, changed
from jccbrain.vision.eye.reader import HP_LINE
from jccbrain.vision.eye.text import Dictionary, find_words, ints
from jccbrain.vision.eye.units import Gallery, detect_bars, star_of

FIXTURES = Path(__file__).parent / "fixtures"
FRAMES = FIXTURES / "frames"
mac = pytest.mark.skipif(sys.platform != "darwin", reason="需要 macOS（Quartz / Apple Vision）")


# ------------------------------------------------------------------ 文字
def test_ints_and_circled_digits():
    assert ints("经验 15/20") == [15, 20]
    assert ints("①②/③") == [12, 3]


def test_find_words_exact_and_fuzzy():
    traits = ["魔战士", "狂战士", "永恒之森", "约德尔人和朋友"]
    assert find_words("魔战士 1/2", traits) == ["魔战士"]          # 3 字不容错，不能认成狂战士
    assert find_words("永恒之林 重装", traits) == ["永恒之森"]       # 4 字容 1 个错字
    assert find_words("约德尔人和朋友狂战士", traits) == ["约德尔人和朋友", "狂战士"]


def test_match_champion():
    d = Dictionary({"赫卡里姆": 3, "蔚": 3, "奥恩": 1}, [])
    assert d.match_champion("赫卡里姆 ◎3") == ("赫卡里姆", 3, True)
    assert d.match_champion("赫卡里娒") == ("赫卡里姆", 3, True)
    assert d.match_champion("铜汤匙") == ("铜汤匙", None, False)
    assert d.match_champion("123") is None


def test_hp_line_pattern():
    for t in ("100", "v100", "X 69", "%100", "••• 67", "5100"):
        assert HP_LINE.fullmatch(t)
    for t in ("示例玩家", "Demo-Player", "2测试玩家甲"):
        assert not HP_LINE.fullmatch(t)


def test_dictionary_from_db_uses_display_trait_names():
    class Hero:
        def __init__(self, name, cost, traits):
            self.name, self.cost, self.traits = name, cost, traits

    class Aug:
        def __init__(self, name):
            self.name = name

    class DB:
        traits = {"约德尔人": None, "斗士": None}
        augments = {"1": Aug("治疗法球 I"), "2": Aug("白银命运+")}

        def pool_heroes(self):
            return [Hero("可酷伯", 1, ("约德尔人", "斗士"))]

    d = Dictionary.from_db(DB())
    assert d.champions == {"可酷伯": 1}
    assert "约德尔人和朋友" in d.traits and "约德尔人" not in d.traits       # 游戏里显示的是全称
    assert d.champion_traits["可酷伯"] == ["约德尔人和朋友", "斗士"]
    assert d.match_augment("治疗法球1") == "治疗法球 I"                     # 罗马数字 I 被认成 1
    assert d.match_augment("白银命运十") == "白银命运+"                     # 容 1 个错字
    assert d.match_augment("别再错过") == "别再错过"                         # 词典里没有就原样


def test_bundled_dictionary_is_complete():
    """dict.json 由数据库生成：本赛季商店英雄齐全，每个英雄都有羁绊（离线回放、测试用它）。"""
    d = Dictionary.from_file()
    assert len(d.champions) >= 60 and len(d.augments) >= 200
    assert {"苍蓝哨戒", "伊莉丝", "慎", "蔚"} <= set(d.champions)
    assert all(d.champion_traits.get(n) for n in d.champions)
    assert {"神谕", "猎人", "野兽之灵", "约德尔人和朋友"} <= set(d.traits)


# ------------------------------------------------------------------ 数字模板
@pytest.mark.parametrize("name,mode,want", [
    (name, *values) for name, values in json.loads((FIXTURES / "digit_cells.json").read_text()).items()
])
def test_digit_templates_on_real_cells(name, mode, want):
    with samples(FIXTURES / "digit_cells.npz") as data:
        cell = data[name]
    if mode == "line":
        assert read_number_line(cell) == want, name
    else:
        assert read_digits(cell, 1136, mode) == want, name


def test_read_digits_rejects_stray_dash():
    from jccbrain.vision.eye import digits as D

    img = np.zeros((40, 80, 3), np.uint8)
    img[18:21, 60:70] = 255                  # 单独一条短横（区域边上的装饰），不能读成「-」
    assert D.read_digits(img, 1136) == ""


# ------------------------------------------------------------------ 图像
def test_cost_from_color():
    assert cost_from_color((0.5, 0.5, 0.52)) == 1         # 灰
    assert cost_from_color((0.2, 0.6, 0.3)) == 2          # 绿
    assert cost_from_color((0.2, 0.4, 0.8)) == 3          # 蓝
    assert cost_from_color((0.6, 0.2, 0.8)) == 4          # 紫
    assert cost_from_color((0.8, 0.65, 0.2)) == 5         # 金
    assert cost_from_color((0.02, 0.02, 0.02)) is None


def test_thumb_change_detection():
    a = np.zeros((30, 90, 3), np.uint8)
    b = a.copy()
    assert not changed(thumb(a), thumb(b))
    b[10:20, 10:40] = 255
    assert changed(thumb(a), thumb(b))


def _synthetic_bar(img, x0, y0, w=68, t=6, star_color=None):
    img[y0 - 3:y0 + t + 3, x0 - 2:x0 + w + 2] = (20, 20, 20)        # 深色边框
    img[y0:y0 + t, x0:x0 + w] = (60, 200, 90)                       # 绿色血条（BGR）
    if star_color is not None:
        img[y0 - 2:y0 + t + 2, x0 - 16:x0 - 4] = star_color


def test_detect_bars_and_star_on_synthetic_frame():
    img = np.full((1136, 1774, 3), 60, np.uint8)
    _synthetic_bar(img, 800, 400, star_color=(40, 170, 220))          # 金铜色 → 1 星
    _synthetic_bar(img, 1000, 450, star_color=(235, 235, 235))        # 银白 → 2 星
    bars = sorted(detect_bars(img), key=lambda b: b.cx)
    assert len(bars) == 2
    assert bars[0].thick == 6 and abs(bars[0].cx - (800 + 33.5) / 1774) < 1e-3
    assert star_of(img, bars[0]) == 1 and star_of(img, bars[1]) == 2


def test_gallery_roundtrip(tmp_path):
    g = Gallery(tmp_path, season=None, pool={"奥恩"})
    v = np.random.default_rng(0).normal(size=768).astype(np.float32)
    v /= np.linalg.norm(v)
    g.add("奥恩", v, None)
    assert g.match(v)[0] == "奥恩"
    far = -v
    assert g.match(far) is None
    assert Gallery(tmp_path, season=None, pool={"奥恩"}).names == {"奥恩": 1}                    # 重新加载


# ------------------------------------------------------------------ 端到端（真实截图）
EXPECTED = {
    "0003.jpg": dict(stage="2-6", timer=13, phase="planning", gold=4, level=5, xp=[8, 20], hp=92,
                     streak={"kind": "win", "n": 1}, odds=[45, 33, 20, 2, 0],
                     shop=["约里克", "维迦", "瑟庄妮", None, None], board=3,
                     trait_counts=[(3, True), (3, True), (1, False), (1, False), (1, False), (1, False),
                                   (1, False), (1, False)]),
    "0021.jpg": dict(stage="3-1", timer=27, gold=24, streak={"kind": "win", "n": 2}, board_count=[5, 5],
                     shop=["绯红树怪", "韦鲁斯", "赫卡里姆", "蔚", "铜汤匙"], item=[4],
                     shop_traits={0: ["峡谷野怪", "猎人"], 3: ["野兽之灵", "主宰"]},
                     players=8),
    "0033.jpg": dict(stage="3-1", phase="planning", gold=26, level=5, xp=[15, 20], hp=92,
                     shop=[None, "韦鲁斯", "赫卡里姆", "蔚", "奥恩"], board=4, stars=[1, 1, 3, 3]),
    "0060.jpg": dict(stage="3-2", timer=5, phase="combat", gold=35, level=6, xp=[0, 36], hp=81,
                     streak={"kind": "loss", "n": 1},
                     shop=["苍蓝哨戒", "苍蓝哨戒", "伊莉丝", "慎", None],
                     shop_traits={0: ["峡谷野怪", "神谕"]}),
    "0069.jpg": dict(players=8, shop_upgrades=[2, 2, None, None, None],
                     trait_counts=[(4, True), (2, True), (2, False), (1, False), (1, False),
                                              (1, False), (1, False), (1, False)]),
    "result_2nd.jpg": dict(phase="ended", placement=2),
}


@mac
@pytest.mark.parametrize("ocr", ["rapid", "vision"])
@pytest.mark.usefixtures("original_frames")
def test_frames_end_to_end(tmp_path, ocr):
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.pyeye import build_reader

    reader = build_reader(None, tmp_path / "gallery", ocr)      # 用内置词典，不依赖同步过的数据库
    for f in sorted(FRAMES.glob("*.jpg")):
        d = reader.read(load_image(f))
        exp = EXPECTED.get(f.name)
        if not exp:
            continue
        for k, v in exp.items():
            if k == "shop":
                got = [(s or {}).get("name") for s in d["shop"]["slots"]]
                assert got == v, (f.name, got)
            elif k == "board":
                assert len(d["board"]) == v, f.name
            elif k == "stars":
                assert sorted(u["star"] for u in d["board"]) == v, f.name
            elif k == "item":
                assert [i for i, s in enumerate(d["shop"]["slots"]) if s and s.get("item")] == v, f.name
            elif k == "shop_traits":
                for i, tr in v.items():
                    assert d["shop"]["slots"][i]["traits"] == tr, (f.name, i)
            elif k == "shop_upgrades":
                assert [(s or {}).get("upgrade") for s in d["shop"]["slots"]] == v, f.name
            elif k == "players":
                assert len(d["players"]) == v, (f.name, d["players"])
            elif k == "trait_counts":
                assert [(t.get("count"), t["active"]) for t in d["traits"]] == v, (f.name, d["traits"])
            else:
                assert d.get(k) == v, (f.name, k, d.get(k))


# ------------------------------------------------------------------ RapidOCR 后端
@mac
@pytest.mark.usefixtures("original_frames")
def test_rapid_line_cache_survives_background_animation():
    """玩家列表背后龙纹在动：名字行按白色字形容差命中缓存，只有血量这类数字行可能重认，结果不变。"""
    pytest.importorskip("rapidocr_onnxruntime")
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.eye.image import crop, load_regions
    from jccbrain.vision.eye.rapid import RapidOCR

    cell = crop(load_image(FRAMES / "0069.jpg"), load_regions()["players"])
    ocr = RapidOCR(fallback=False)
    first = [l.text for l in ocr.recognize_batch([cell])[0]]
    n_first = ocr.last_rec
    assert any(len(t) >= 4 and t.endswith("°") for t in first) and "69" in first

    rng = np.random.default_rng(0)
    moved = cell.astype(np.int16)
    bg = cell.min(axis=2) <= 140                                 # 只动背景（非白色）像素
    moved[bg] += rng.integers(-25, 26, size=(int(bg.sum()), 1))
    moved = np.clip(moved, 0, 255).astype(np.uint8)
    second = [l.text for l in ocr.recognize_batch([moved])[0]]
    assert ocr.last_rec < n_first / 2
    names = lambda ts: [t for t in ts if len(t) >= 2 and not any(c.isdigit() for c in t)]   # noqa: E731
    assert names(second) == names(first)


@mac
@pytest.mark.usefixtures("original_frames")
def test_read_shop_on_bottom_strip_matches_full_read_and_reuses_glyphs(tmp_path):
    """快速读商店只看窗口下方一条：英雄卡名、费用、星标、金币与完整读取一致；重复的卡名走字形缓存。"""
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.eye.reader import SHOP_STRIP_TOP
    from jccbrain.vision.pyeye import build_reader

    full_reader = build_reader(None, tmp_path / "g1", "rapid")
    fast_reader = build_reader(None, tmp_path / "g2", "rapid")
    hits = compared = 0
    for f in sorted(FRAMES.glob("*.jpg")) * 2:
        img = load_image(f)
        full = full_reader.read(img)
        strip = img.copy()
        strip[:int(np.floor(SHOP_STRIP_TOP * img.shape[0]))] = 0
        fast = fast_reader.read_shop(strip)
        hits += fast_reader.last_glyph_hits
        assert fast["shop"]["open"] == full["shop"]["open"], f.name
        if not full["shop"]["open"]:
            continue
        compared += 1
        assert fast.get("gold") == full.get("gold"), f.name
        for a, b in zip(full["shop"]["slots"], fast["shop"]["slots"]):
            if a and a.get("item"):
                assert b and (b.get("unsure") or b.get("item")), f.name   # 快速读不判道具，标不确定
                continue
            assert (a and a["name"], a and a.get("cost"), a and a.get("upgrade")) == \
                   (b and b["name"], b and b.get("cost"), b and b.get("upgrade")), f.name
    assert compared and hits


def test_fast_shop_recognizes_item_cards_seen_by_full_read():
    """快速读不读羁绊行：完整读取认定过的道具卡名才认作道具卡，其余认不出的标不确定。"""
    from types import SimpleNamespace

    from jccbrain.vision.eye.ocr import Line
    from jccbrain.vision.eye.reader import GameReader

    reader = GameReader.__new__(GameReader)
    reader.regions = {"shop": SimpleNamespace(cell=lambda i, j: None)}
    reader.dict = SimpleNamespace(match_champion=lambda t: (t, None, False) if t else None, traits=[],
                                  champion_traits={})
    reader.shop_items = set()
    img = np.zeros((10, 10, 3), np.uint8)
    cells = {"shop": [[Line("小饰品罐", 1, 0, 0, 1, 1)]] + [[]] * 4}
    import jccbrain.vision.eye.reader as R
    orig = R.mean_rgb, R.upgrade_stars, R.crop, R.upgrade_region
    R.mean_rgb, R.upgrade_stars, R.crop, R.upgrade_region = (lambda *a, **k: (0, 0, 0)), (lambda p: None), \
        (lambda img, r: None), (lambda r: None)
    try:
        assert reader._parse_shop(img, cells, True, traits=False)["slots"][0] == {"name": "小饰品罐", "unsure": True}
        assert reader._parse_shop(img, cells, True, traits=True)["slots"][0]["item"]      # 完整读取：无羁绊 → 道具
        assert reader._parse_shop(img, cells, True, traits=False)["slots"][0]["item"]     # 之后快速读也认得
    finally:
        R.mean_rgb, R.upgrade_stars, R.crop, R.upgrade_region = orig


@mac
@pytest.mark.usefixtures("original_frames")
def test_read_shop_with_traits_matches_full_read_on_items(tmp_path):
    """带羁绊行的快速读：道具卡/认不准的判定与完整读取一致（代替为认不准的卡做完整读取）。"""
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.eye.reader import SHOP_STRIP_TOP
    from jccbrain.vision.pyeye import build_reader

    full_reader = build_reader(None, tmp_path / "g1", "rapid")
    fast_reader = build_reader(None, tmp_path / "g2", "rapid")
    compared = 0
    for f in sorted(FRAMES.glob("*.jpg")):
        img = load_image(f)
        full = full_reader.read(img)
        if not full["shop"]["open"]:
            continue
        strip = img.copy()
        strip[:int(np.floor(SHOP_STRIP_TOP * img.shape[0]))] = 0
        fast = fast_reader.read_shop(strip, traits=True)
        for a, b in zip(full["shop"]["slots"], fast["shop"]["slots"]):
            key = lambda s: s and (s["name"], bool(s.get("item")), bool(s.get("unsure")), s.get("cost"))
            assert key(a) == key(b), f.name
            compared += 1
    assert compared


@mac
@pytest.mark.usefixtures("original_frames")
def test_conditional_trait_read_learns_only_the_matching_shops_item(tmp_path, monkeypatch):
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.eye.image import crop
    from jccbrain.vision.eye.shop import name_glyph
    from jccbrain.vision.pyeye import build_reader

    reader = build_reader(None, tmp_path / "gallery", "rapid")
    img = load_image(FRAMES / "0021.jpg")
    reads = []
    read_cells = reader.read_cells

    def track(*args, **kwargs):
        reads.append(kwargs["only"])
        return read_cells(*args, **kwargs)

    monkeypatch.setattr(reader, "read_cells", track)
    slots = reader.read_shop(img)["shop"]["slots"]
    names = [s["name"] for s in slots]
    assert names[-1] == "铜汤匙" and slots[-1]["unsure"]

    # 道具名没变，但另一格还在动画中；此时不能查羁绊或写入道具字形。
    wrong = ["另一张", *names[1:]]
    assert reader.read_shop(img, traits_if_names=wrong)["shop"]["slots"][-1]["unsure"]
    assert "铜汤匙" not in reader.shop_items and not any("shop_traits" in regions for regions in reads)

    assert reader.read_shop(img, traits_if_names=names)["shop"]["slots"][-1]["item"]
    assert not any("shop_traits" in regions or "shop_buttons" in regions for regions in reads)
    glyph = name_glyph(crop(img, reader.regions["shop"].cell(4, 0)))
    assert reader.shop_glyphs.get(glyph) is not None   # 即使卡名这次走的是同格像素缓存

    # 刷新费读不到时，按钮仍能辨认开店；两者都消失时识别为关店。
    crop(img, reader.regions["refresh_cost"])[:] = 0
    fast = reader.read_shop(img)
    assert "refresh_cost" not in fast and fast["shop"]["open"] and reads[-1] == {"shop_buttons"}
    crop(img, reader.regions["shop_buttons"])[:] = 0
    assert not reader.read_shop(img)["shop"]["open"]


@mac
@pytest.mark.usefixtures("original_frames")
def test_missing_item_frame_uses_traits_and_never_classifies_a_hero_from_its_border(tmp_path, monkeypatch):
    from jccbrain.vision.eye import reader as eye
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.pyeye import build_reader

    reader = build_reader(None, tmp_path / "gallery", "rapid")
    img = load_image(FRAMES / "0021.jpg")
    shop = reader.regions["shop"]
    assert [eye.has_item_frame(img, shop.cell(i, 0)) for i in range(5)] == [False] * 4 + [True]
    # 缺少模版或换皮时，仍在稳定帧实际读取未知格的羁绊。
    monkeypatch.setattr(eye, "has_item_frame", lambda *_: False)
    reads = []
    original = reader.read_cells

    def read_cells(*args, **kwargs):
        reads.append(kwargs["only"])
        return original(*args, **kwargs)

    monkeypatch.setattr(reader, "read_cells", read_cells)
    slots = reader.read_shop(img, traits=True)["shop"]["slots"]
    assert slots[-1]["item"] and not any(s.get("item") for s in slots[:4])
    assert {"shop_traits"} in reads


@mac
@pytest.mark.usefixtures("original_frames")
def test_periodic_check_uses_same_phase_shop_and_inventory_as_full_vision(tmp_path):
    from jccbrain.core.models import GameState
    from jccbrain.vision.eye.capture import load_image
    from jccbrain.vision.pyeye import build_reader

    full = build_reader(None, tmp_path / "full", "rapid")
    check = build_reader(None, tmp_path / "check", "rapid")
    phases = set()
    for path in sorted(FRAMES.glob("*.jpg")):
        img = load_image(path)
        a = GameState.from_dict(full.read(img))
        b = GameState.from_dict(check.read(img, roll_checkpoint=True))
        phases.add(b.phase.value)
        for key in ("phase", "can_act", "stage", "timer", "placement", "gold", "refresh_cost", "level", "odds",
                    "shop_names", "bench_free", "board", "bench", "units_stale"):
            assert getattr(b, key) == getattr(a, key), (path.name, key)
        assert b.owned_copies() == a.owned_copies()
        if not a.can_act:
            assert b.augments == a.augments
    assert {"planning", "combat", "ended"} <= phases


def test_player_panel_shortcut_requires_four_ranked_portraits_in_supported_layout():
    import cv2
    from jccbrain.vision.eye.scout import PLAYER_STEP, PLAYER_Y0, has_player_list

    img = np.zeros((1136, 1774, 3), np.uint8)
    for row in range(4):
        y = round((PLAYER_Y0 + row * PLAYER_STEP) * img.shape[0])
        cv2.circle(img, (round(.97 * img.shape[1]), y), 27, (0, 112, 230), 6)
        assert has_player_list(img) is (row == 3)
    assert not has_player_list(cv2.resize(img, (1280, 720)))
