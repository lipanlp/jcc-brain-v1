"""用本地对局录像和真实截图回放测试自动 D 牌：真实像素 + 真实识别器 + 真实 AutoRollMode，不点击游戏。

    PYTHONPATH=src .venv/bin/python scripts/replay_autoroll.py
    PYTHONPATH=src .venv/bin/python scripts/replay_autoroll.py --games 12 --lag-frames 1 --json var/replay.json

录像里玩家自己刷新得很少（一局里只有十来个不同的商店），所以商店用真实卡面重组：
- 卡库：从录像和本地截图里，用完整识别读出每张商店卡（卡图、星标、卡名、费用底色）的像素和卡名。
- 每次刷新从卡库随机抽 5 张，贴到一张真实对局截图的 5 个商店格里（像素原样，只是换了格子）。
  完整读取跑整张图；快速读商店把窗口下方横条以上涂黑（与视频流/横条截图一致）；同一个识别器，
  字形缓存从空开始、跨局保留，和实际运行一样。
- 点刷新：扣 2 金，换新商店（--lag-frames 让刷新后头几次读取仍看到旧画面）。
- 点买卡：按真实卡名扣费、放进备战席（三合一）、该格涂成真实空格；金币、备战席由模拟器维护，
  快速读与 PyEyeProvider.read_shop 一样沿用上次完整读取的棋盘/备战席。
核对：按屏幕上真实的商店 + 模拟器真实持有判断每一步应买（模式认错或漏认目标都算漏买）；
另统计快速读卡名差异和局内相邻两次模拟点击的间隔（含购买、刷新和限速）。整窗核对使用同样的整窗
截图延迟；识别耗时是真实的。
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
import traceback
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from bench_autoroll import Timing, audit_buys, database_snapshot, end_category  # noqa: E402
from jccbrain.actuator.actions import BuyShop, Reroll  # noqa: E402
from jccbrain.actuator.executor import DryRunExecutor  # noqa: E402
from jccbrain.actuator.layout import Layout  # noqa: E402
from jccbrain.actuator.safety import SafetyGuard  # noqa: E402
from jccbrain.core.models import GameState  # noqa: E402
from jccbrain.core.rules import load_rules  # noqa: E402
from jccbrain.core.settings import Settings  # noqa: E402
from jccbrain.engine.advisor import HeuristicAdvisor  # noqa: E402
from jccbrain.modes.autoroll import AutoRollMode, RollTarget  # noqa: E402
from jccbrain.modes.base import ModeSink  # noqa: E402
from jccbrain.vision.base import VisionProvider  # noqa: E402
from jccbrain.vision.eye.image import Region, load_regions  # noqa: E402
try:
    from jccbrain.vision.eye.reader import SHOP_STRIP_TOP  # noqa: E402
except ImportError:                                         # 对照改动前的代码时没有这个常量
    SHOP_STRIP_TOP = .77

DEFAULT_FRAME_DIRS = ("game-eye/samples", "game-eye/samples/track", "var/vision-module-optimization/batch-B7",
                      *(f"var/vision-module-optimization/replay-samples/{d}"
                        for d in ("heroes", "digits", "population", "pve", "stagebar")))
CARD_TOP, CARD_BOTTOM = .832, .988        # 商店卡：左上星标（卡名格上方 .115）到卡名格底


def card_box(img: np.ndarray, slot: int) -> tuple[int, int, int, int]:
    shop = load_regions()["shop"].cell(slot, 0)
    return Region(shop.x, CARD_TOP, shop.w, CARD_BOTTOM - CARD_TOP).px(img)


def collect(dirs: list[Path], make_reader):
    """完整识别各目录截图：返回 (底图列表, 卡库, 空格样本)。每个目录单独一个识别器按顺序读。"""
    from jccbrain.vision.eye.capture import load_image

    bases, cards, empties, seen = [], [], [], set()
    for directory in dirs:
        reader = make_reader()
        for f in sorted(f for f in directory.iterdir() if f.suffix.lower() in (".jpg", ".png")):
            img = load_image(f)
            if img.shape[:2] != (1136, 1774):
                continue
            d = reader.read(img)
            shop = d.get("shop") or {}
            if not shop.get("open") or len(shop.get("slots") or []) != 5:
                continue
            slots = shop["slots"]
            if all(slots) and len(bases) < 40:
                bases.append((f"{directory.name}/{f.name}", img))
            for k, s in enumerate(slots):
                x0, y0, x1, y1 = card_box(img, k)
                patch_ = img[y0:y1, x0:x1].copy()
                if s is None:
                    if len(empties) < 20:
                        empties.append(patch_)
                    continue
                key = (s["name"], patch_[::4, ::4].tobytes())
                if key in seen:
                    continue
                seen.add(key)
                cards.append({"name": s["name"], "item": bool(s.get("item")), "img": patch_,
                              "src": f"{directory.name}/{f.name}#{k}"})
    return bases, cards, empties


class ReplayGame(VisionProvider):
    name = "replay-autoroll"

    def __init__(self, reader, bases, cards, empties, db, rng, targets, args):
        self.reader, self.bases, self.cards, self.empties, self.db, self.rng = reader, bases, cards, empties, db, rng
        self.executor = None
        self.full_s, self.strip_s = args.full_capture_ms / 1000, args.strip_capture_ms / 1000
        self.lag_frames = args.lag_frames
        self.by_name: dict[str, list[int]] = {}
        for i, c in enumerate(cards):
            self.by_name.setdefault(c["name"], []).append(i)
        self.names = sorted(self.by_name)
        self.gold, self.level = args.gold, 7
        self.bench = [(t.name, 1) for t in targets]
        self.full_bench = list(self.bench)
        self.shop = self._draw()
        self.visible = self.shop
        self.lag_left = 0
        self.base_raw = None
        self.reads = self.shop_reads = self.refreshes = self.purchases = self.rejected = 0
        self.mismatches: list[dict] = []
        self.unsure: Counter = Counter()        # 快速读标不确定（非道具）的格：(看到的, 真实卡名)
        self.shop_compared = 0
        self._rendered = None
        self.click_times: list[float] = []

    def _draw(self):
        """新商店：底图 + 5 张卡（按卡名均匀抽，再抽该卡名的一张真实卡面）。"""
        names = [self.rng.choice(self.names) for _ in range(5)]
        return {"base": self.rng.randrange(len(self.bases)), "cards": [self.rng.choice(self.by_name[n]) for n in names],
                "sold": set(), "id": self.rng.getrandbits(32)}

    def _image(self, shop) -> np.ndarray:
        key = (shop["id"], tuple(sorted(shop["sold"])))
        if self._rendered and self._rendered[0] == key:
            return self._rendered[1]
        img = self.bases[shop["base"]][1].copy()
        for k, ci in enumerate(shop["cards"]):
            x0, y0, x1, y1 = card_box(img, k)
            patch_ = self.empties[k % len(self.empties)] if k in shop["sold"] and self.empties else self.cards[ci]["img"]
            h, w = min(y1 - y0, patch_.shape[0]), min(x1 - x0, patch_.shape[1])
            img[y0:y0 + h, x0:x0 + w] = patch_[:h, :w]
        self._rendered = (key, img)
        return img

    # ------------------------------------------------------------ 真值
    def truth_names(self, shop=None):
        shop = self.shop if shop is None else shop
        return [None if k in shop["sold"] else self.cards[ci]["name"] for k, ci in enumerate(shop["cards"])]

    def truth_state(self):
        slots = [None if n is None or self.cards[ci]["item"] or not self.db.hero(n)
                 else {"name": n, "cost": self.db.hero(n).cost}
                 for n, ci in zip(self.truth_names(), self.shop["cards"])]
        return self._state({"shop": {"open": True, "slots": slots}}, self.bench)

    def _state(self, d, bench):
        d = dict(d)
        # 卡面来自不同截图，阶段识别靠前后帧；这里由模拟器给定为准备阶段，金币/持有也以模拟器为准。
        d["phase"], d["gold"], d["level"], d["refresh_cost"] = "planning", self.gold, self.level, 2
        d["bench"] = [{"slot": i, "name": n, "star": s} for i, (n, s) in enumerate(bench)]
        d["board"] = []
        return GameState.from_dict(d)

    def _see(self):
        if self.lag_left:
            self.lag_left -= 1
        else:
            self.visible = {**self.shop, "sold": set(self.shop["sold"])}

    # ------------------------------------------------------------ 视觉接口
    def read(self, fresh=True):
        return self._read_window(False)

    def read_roll_checkpoint(self):
        return self._read_window(True)

    def _read_window(self, checkpoint):
        self.reads += 1
        time.sleep(self.full_s)
        self._see()
        d = self.reader.read(self._image(self.visible), roll_checkpoint=checkpoint)
        if checkpoint:
            d["_ms"] = {"roll_checkpoint": True, "glyph_hits": self.reader.last_glyph_hits}
        self.full_bench = list(self.bench)
        st = self._state(d, self.full_bench)
        self.base_raw = st.raw
        return st

    shop_traits_read = True
    shop_traits_on_match = True

    def read_shop(self, traits=False, *, traits_if_names=None):
        if self.base_raw is None:
            return self.read()
        self.shop_reads += 1
        time.sleep(self.strip_s)
        self._see()
        img = self._image(self.visible).copy()
        img[:int(np.floor(SHOP_STRIP_TOP * img.shape[0]))] = 0
        fast = self.reader.read_shop(img, traits=traits, traits_if_names=traits_if_names)
        d = {k: v for k, v in self.base_raw.items() if k not in ("gold", "interest", "refresh_cost", "shop", "_ms")}
        d.update(fast)
        d["_ms"] = {"shop_only": True, "glyph_hits": self.reader.last_glyph_hits}
        st = self._state(d, self.full_bench)
        st.raw["_ms"]["traits"] = traits or (st.shop_open and st.shop_names == traits_if_names)
        self.shop_compared += 1
        truth = self.truth_names(self.visible)
        bad = [k for k, (a, b) in enumerate(zip(st.shop_names, truth))
               if a != b and not (st.shop[k] and (st.shop[k].unsure or st.shop[k].item))
               and not self.cards[self.visible["cards"][k]]["item"]]
        for k, slot in enumerate(st.shop):
            if slot and slot.unsure and not slot.item:
                self.unsure[(slot.name, truth[k])] += 1
        if bad:
            self.mismatches.append({"seen": st.shop_names, "truth": truth,
                                    "cards": [self.cards[self.visible["cards"][k]]["src"] for k in bad]})
        return st

    def on_action(self, action, real):
        if real:
            raise RuntimeError("回放测试禁止真实执行器")
        self.click_times.append(time.perf_counter())  # 已通过限速，模拟点击即将按下
        # 点击按下耗时：快速模式约 30 ms，普通约 45 ms；点击后的等待由 DryRunExecutor.delay_s 模拟
        time.sleep(0.03 if getattr(self.executor, "quick_s", None) is not None else 0.045)
        if isinstance(action, Reroll):
            if self.gold < 2:
                self.rejected += 1
                return
            self.gold -= 2
            self.shop = self._draw()
            self.lag_left = self.lag_frames
            self.refreshes += 1
        elif isinstance(action, BuyShop):
            name = self.truth_names()[action.slot]
            card = self.cards[self.shop["cards"][action.slot]]
            hero = self.db.hero(name) if name and not card["item"] else None
            merges = self.bench.count((name, 1)) >= 2
            if not hero or self.gold < hero.cost or (len(self.bench) >= 9 and not merges):
                self.rejected += 1
                return
            self.gold -= hero.cost
            self.shop["sold"].add(action.slot)
            self.purchases += 1
            self.bench.append((name, 1))
            for star in range(1, 4):
                while self.bench.count((name, star)) >= 3:
                    for _ in range(3):
                        self.bench.remove((name, star))
                    self.bench.append((name, star + 1))
        else:
            raise RuntimeError(f"回放测试收到未支持的动作：{action}")


def run_game(db, rules, reader, bases, cards, empties, args, index, pool_names):
    rng = random.Random(args.seed + index)
    targets = [RollTarget(n, 2) for n in rng.sample(pool_names, 2)]
    game = ReplayGame(reader, bases, cards, empties, db, rng, targets, args)
    guard = SafetyGuard(max_actions_per_sec=6, failsafe_corner=False)
    executor = game.executor = DryRunExecutor(Layout(), guard, delay_s=0.06)
    executor.listeners.append(game.on_action)
    ctx = SimpleNamespace(settings=Settings(), db=db, rules=rules, vision=game, guard=guard,
                          executor=executor, advisor=HeuristicAdvisor(db, rules), extra_taken={})
    mode = AutoRollMode(ctx, ModeSink(), targets=targets, keep_gold=0, max_rolls=args.max_rolls)
    oracle = Counter(checks=0, wrong=0, missed=0, expected=0, invalid=0)
    examples = []
    original = mode._buys
    timings = {k: Timing() for k in ("read", "read_shop", "read_roll_checkpoint", "execute")}

    def checked(state, need):
        actions = original(state, need)
        result = audit_buys(game.truth_state(), targets, actions, db)
        oracle.update(result)
        if (result["wrong"] or result["missed"] or result["invalid"]) and len(examples) < 5:
            examples.append({"seen": state.shop_names, "truth": game.truth_names(), "gold": game.gold,
                             "bench": list(game.bench), "actions": [repr(a) for a in actions], **result})
        return actions

    error = None
    with ExitStack() as stack:
        for obj, method in ((game, "read"), (game, "read_shop"), (game, "read_roll_checkpoint"), (executor, "execute")):
            stack.enter_context(patch.object(obj, method, timings[method].wrap(getattr(obj, method))))
        stack.enter_context(patch.object(mode, "_buys", checked))
        started = time.perf_counter()
        try:
            reason = mode.loop()
        except Exception:  # noqa: BLE001 - 稳定性测试要把异常记下来
            reason, error = "异常", traceback.format_exc()
        wall = time.perf_counter() - started
    return {"run": index + 1, "targets": [t.name for t in targets], "rolls": mode.rolls, "bought": mode.bought,
            "purchases": game.purchases, "refreshes": game.refreshes, "rejected": game.rejected,
            "reason": reason, "end": end_category(reason), "error": error, "wall_s": wall,
            "reads": game.reads, "full_reads": dict(getattr(mode, "full_reads", {})), "shop_reads": game.shop_reads, "shop_compared": game.shop_compared,
            "mismatches": game.mismatches, "unsure": {f"{a}→{b}": n for (a, b), n in game.unsure.items()},
            "oracle": dict(oracle), "oracle_examples": examples,
            "click_gaps_ms": [round((b - a) * 1000, 2) for a, b in zip(game.click_times, game.click_times[1:])],
            "timings": {k: {"calls": v.calls, "s": v.seconds} for k, v in timings.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, help="对局录像目录（默认最新一局有截图的）")
    parser.add_argument("--frames", type=Path, nargs="*", help="另外的截图目录（默认标准集、连续帧和视觉样本）")
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gold", type=int, default=50)
    parser.add_argument("--max-rolls", type=int, default=30)
    parser.add_argument("--lag-frames", type=int, default=0)
    parser.add_argument("--full-capture-ms", type=float, default=57)
    parser.add_argument("--strip-capture-ms", type=float, default=18, help="视频流 18；关视频流时 CG 横条 39")
    parser.add_argument("--db", type=Path, default=ROOT / "var/jcc.sqlite3")
    parser.add_argument("--gallery", type=Path, default=ROOT / "var/gallery")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    session = args.session or max((p for p in (ROOT / "var/sessions").iterdir() if any((p / "frames").glob("*.jpg"))),
                                  key=lambda p: p.name)
    settings = Settings()
    rules = load_rules(settings.data.season_id)
    from jccbrain.vision.pyeye import build_reader

    with database_snapshot(args.db, settings.data.season_id) as (db, _hash), \
            tempfile.TemporaryDirectory(prefix="replay-autoroll-") as tmp:
        gallery = Path(tmp) / "gallery"
        if args.gallery.is_dir():
            shutil.copytree(args.gallery, gallery)       # 自动标注只写临时副本
        t0 = time.perf_counter()
        extra = args.frames if args.frames is not None else [ROOT / d for d in DEFAULT_FRAME_DIRS if (ROOT / d).is_dir()]
        dirs = [session / "frames", *extra]
        bases, cards, empties = collect(dirs, lambda: build_reader(db, gallery, "rapid"))
        names = Counter(c["name"] for c in cards if not c["item"])
        print(f"{len(dirs)} 个截图目录（录像 {session.name}）：底图 {len(bases)} 张，卡面 {len(cards)} 张"
              f"（{len(names)} 个英雄、道具卡 {sum(c['item'] for c in cards)} 张），空格 {len(empties)} 个；"
              f"读取 {time.perf_counter() - t0:.0f}s", flush=True)
        if not bases or len(names) < 5:
            raise SystemExit("截图太少，无法回放")
        reader = build_reader(db, gallery, "rapid")      # 模式用的识别器：字形缓存从空开始，跨局保留
        reader.ocr.warmup()
        pool_names = [n for n in sorted(names) if db.hero(n) and db.hero(n).cost <= 4]
        games = []
        for index in range(args.games):
            g = run_game(db, rules, reader, bases, cards, empties, args, index, pool_names)
            games.append(g)
            per = g["wall_s"] * 1000 / g["rolls"] if g["rolls"] else float("nan")
            print(f"  [{index + 1}/{args.games}] {'、'.join(g['targets'])}：{g['reason']}；"
                  f"{per:.0f} ms/刷新，完整读 {g['reads']}、快速读 {g['shop_reads']}，"
                  f"误买 {g['oracle']['wrong']} 漏买 {g['oracle']['missed']} 应买 {g['oracle']['expected']}，"
                  f"快速读认错 {len(g['mismatches'])}" + ("，⚠️ 异常" if g["error"] else ""), flush=True)
    rolls = sum(g["rolls"] for g in games)
    wall = sum(g["wall_s"] for g in games)
    oracle = Counter()
    for g in games:
        oracle.update(g["oracle"])
    summary = {"session": session.name, "bases": len(bases), "cards": len(cards), "heroes": len(names),
               "games": len(games), "rolls": rolls, "bought": sum(g["bought"] for g in games),
               "ms_per_roll": round(wall * 1000 / rolls, 1) if rolls else None,
               "reads_per_roll": round(sum(g["reads"] for g in games) / rolls, 3) if rolls else None,
               "shop_reads_per_roll": round(sum(g["shop_reads"] for g in games) / rolls, 3) if rolls else None,
               "ends": dict(Counter(g["end"] for g in games)), "errors": sum(bool(g["error"]) for g in games),
               "oracle": dict(oracle), "rejected": sum(g["rejected"] for g in games),
               "unsure": dict(sum((Counter(g["unsure"]) for g in games), Counter()).most_common(15)),
               "full_read_reasons": dict(sum((Counter(g["full_reads"]) for g in games), Counter())),
               "shop_compared": sum(g["shop_compared"] for g in games),
               "shop_mismatches": sum(len(g["mismatches"]) for g in games)}
    gaps = [ms for g in games for ms in g["click_gaps_ms"]]
    summary["click_gaps_ms"] = {"count": len(gaps), "over_250": sum(ms > 250 for ms in gaps),
                                **({f"p{q}": round(float(np.percentile(gaps, q)), 1)
                                    for q in (50, 95, 99, 100)} if gaps else {})}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for g in games:
        for e in g["oracle_examples"] + g["mismatches"][:3]:
            print("  例：", g["run"], e)
        if g["error"]:
            print(g["error"])
    if args.json:
        args.json.write_text(json.dumps({"config": {k: str(v) for k, v in vars(args).items()}, "summary": summary,
                                         "games": games}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return int(bool(summary["errors"] or oracle["wrong"] or oracle["missed"] or oracle["invalid"]
                    or summary["rejected"] or summary["shop_mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
