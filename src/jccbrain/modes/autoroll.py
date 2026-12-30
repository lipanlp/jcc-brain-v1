"""自动 D 牌（半自动）。

逻辑：
1. 目标卡：用户指定，或取目标阵容里需要升星的卡（主 C / 追三星的卡优先）。
2. 每轮：读画面 → 商店里有还缺的目标卡就买 → 没有就刷新 → 等商店换了再读。
3. 停止：没有目标 / 目标星级无效 / 全部凑齐（固定行为）/ 金币到保留线 /
   达到最大刷新次数 / 离开准备或战斗阶段 / 商店关闭 / 急停。
4. 无进展保护：连续 2 批买卡未生效 / 连续 5 帧读不到金币 / 连续 3 次刷新未生效。
5. 每次刷新报告单次命中率；蒙特卡洛在缺口变化或每 5 次刷新时重算。
6. 提速：刷新后只快速读商店（只截窗口下方一条，卡名字形缓存，不识别单位/装备/玩家）；
   金币已扣、五格卡名全部换新且命中字形缓存时可一帧确认。其余商店等两帧卡名一致，
   新出现的陌生卡等三帧一致，在第三帧辨认道具边框，仍有疑问再读羁绊。每隔最多 FULL_READ_EVERY
   次刷新，把一帧商店确认用于整窗阶段及持有核对；商店关闭或迟迟未稳定时完整读取。
   买卡后一帧同时确认“买的格子空了、其余格不变、金币正好扣了卡费”，即可在本地记账
   （拥有张数 / 备战席空位 / 合成，算法与选卡时相同），否则完整读取；判定凑齐前先完整读取核实。
   快速读优先用 ScreenCaptureKit 视频流（use_stream，同进程，失败退回 CG 截图）。
   D 牌期间点击用快速模式（不额外等待），限速临时放宽到 ROLL_ACTIONS_PER_SEC。
   概率报告（含蒙特卡洛）在后台线程按顺序输出，不占 D 牌主循环；结束前等报告写完。

AutoRollSettings 参数：
- keep_gold：保留金币，默认 0，运行时夹到 0～100。
- target_star：自动目标的默认星级，默认 2，运行时夹到 1～3；有效阵容星级优先。
- max_rolls：最多刷新次数，默认 30，运行时夹到 0～200。
- buy_pairs_only：默认 False；尚未持有的目标仅在商店能凑对时购买。
- use_stream：默认 True；快速读商店用 ScreenCaptureKit 视频流，关掉则只用 CG 截图。
- read_interval_ms：D 牌期间完整读取的读帧间隔，默认 100 ms，运行时夹到 0～1000 ms，结束后恢复；
  刷新后的快速读商店不受此间隔约束。
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, deque
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real

from jccbrain.actuator.actions import BuyShop, Reroll
from jccbrain.core.models import COPIES_PER_STAR, GameState
from jccbrain.engine.odds import any_hit_per_roll, simulate_rolldown
from jccbrain.modes.base import Mode


MAX_BUY_STALLS = 2
MAX_GOLD_MISSES = 5
MAX_REROLL_STALLS = 3
REPORT_SIM_EVERY = 5
log = logging.getLogger(__name__)
FULL_READ_EVERY = 15        # 快速读商店之间穿插完整读取，核对阶段与棋盘
SHOP_WAIT_S = 0.8           # 点击后等商店变化的上限
SHOP_POLL_S = 0.0           # 快速读之间不额外等待：截图本身约 40 ms
MAX_SHOP_POLLS = 24
ROLL_ACTIONS_PER_SEC = 15.0


def _clamp(value, lo, hi, default):
    """数字先取整再夹紧；布尔值、非数字及无法取整的值使用默认值。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        return default
    try:
        value = int(value)
    except (ValueError, OverflowError):
        return default
    return max(lo, min(hi, value))


@dataclass
class Ledger:
    """上次完整读取之后、已确认的买卡带来的变化；每次完整读取清零。"""
    owned: Counter = field(default_factory=Counter)      # 折合 1 星张数
    bench1: Counter = field(default_factory=Counter)     # 备战席 1 星张数
    free: int = 0                                        # 备战席空位

    def __post_init__(self):
        self.owned, self.bench1 = Counter(self.owned), Counter(self.bench1)

    def __bool__(self) -> bool:
        return bool(+self.owned or self.free or any(self.bench1.values()))

    def add(self, other: "Ledger") -> None:
        self.owned.update(other.owned)
        self.bench1.update(other.bench1)
        self.free += other.free


@dataclass
class RollTarget:
    name: str
    star: int = 2           # 要升到几星


class AutoRollMode(Mode):
    key = "autoroll"
    title = "自动 D 牌"
    acts = True

    def __init__(self, ctx, sink, targets: list[RollTarget] | None = None,
                 keep_gold: int | None = None, max_rolls: int | None = None):
        super().__init__(ctx, sink)
        cfg = ctx.settings.autoroll
        self._cfg = deepcopy(cfg)
        self._refresh_cost = deepcopy(ctx.rules.refresh_cost)
        self.targets = deepcopy(targets)
        self._resolved_targets = None
        self.keep_gold = _clamp(cfg.keep_gold if keep_gold is None else keep_gold, 0, 100, 0)
        self.max_rolls = _clamp(cfg.max_rolls if max_rolls is None else max_rolls, 0, 200, 30)
        self.rolls = 0
        self.bought = 0
        self._sim_rate: float | None = None
        self._sim_need: dict[str, int] | None = None
        self._sim_roll = -1
        self._ledger = Ledger()
        self._plan = Ledger()
        self._last_inventory_roll = 0
        self.full_reads: Counter = Counter()     # 完整读取的原因计数，便于实战排查速度
        self._still_unsure: set[str] = set()     # 完整读取后仍认不准的卡名：再看到不用为它补完整读取
        self._report_jobs: deque = deque()
        self._report_cv = threading.Condition()
        self._report_thread: threading.Thread | None = None
        self._step_ms: list[int] = []            # 每次刷新（含等新商店、补完整读）的耗时
        self._wait_info: dict = {}               # 最近一次 _wait_shop 的轮询次数/截图来源/字形命中

    # ------------------------------------------------------------ 目标
    def resolve_targets(self, state: GameState) -> list[RollTarget]:
        if self._resolved_targets is not None:
            return deepcopy(self._resolved_targets)
        if self.targets is not None:
            self._resolved_targets = deepcopy(self.targets)
            return deepcopy(self._resolved_targets)
        adv = self.advise(state)
        if not adv.target:
            self._resolved_targets = []
            return []
        star = _clamp(self._cfg.target_star, 1, 3, 2)
        heroes = adv.target.comp.heroes
        # 优先：阵容标注要追星的卡 + 主副 C；都没有时取全部核心卡
        picked = [h for h in heroes if h.star_target or h.is_carry or h.is_subcarry] or \
                 [h for h in heroes if h.is_core]
        self._resolved_targets = [RollTarget(h.name, h.star_target if h.star_target in COPIES_PER_STAR else star)
                                  for h in picked]
        return deepcopy(self._resolved_targets)

    @staticmethod
    def need(state: GameState, targets: list[RollTarget], extra: Counter | None = None) -> dict[str, int]:
        owned = state.owned_copies()
        if extra:
            owned.update(extra)
        return {t.name: COPIES_PER_STAR[t.star] - owned.get(t.name, 0)
                for t in targets if COPIES_PER_STAR[t.star] - owned.get(t.name, 0) > 0}

    def _need(self, state: GameState, targets: list[RollTarget]) -> dict[str, int]:
        return self.need(state, targets, self._ledger.owned)

    def _full_read(self, reason: str) -> GameState:
        self.full_reads[reason] += 1
        t0 = time.perf_counter()
        st = self.read()
        self._wait_info["full"] = f"{reason} {(time.perf_counter() - t0) * 1000:.0f}ms"
        self._still_unsure.update(s.name for s in st.shop if s and s.unsure and not s.item)
        self._ledger = Ledger()
        self._last_inventory_roll = self.rolls
        return st

    # ------------------------------------------------------------ 主循环
    def loop(self) -> str:
        for target in self.targets or []:
            if target.star not in COPIES_PER_STAR:
                return f"目标星级无效：{target.name}{target.star}星"
        cfg = self._cfg
        interval_ms = _clamp(cfg.read_interval_ms, 0, 1000, 100)
        guard, executor = self.ctx.guard, self.ctx.executor
        limit = getattr(guard, "max_actions_per_sec", None)
        limit = max(limit, ROLL_ACTIONS_PER_SEC) if isinstance(limit, Real) and not isinstance(limit, bool) else ROLL_ACTIONS_PER_SEC
        vision = self.ctx.vision
        with vision.fast_frames(interval_ms / 1000), \
                (vision.streaming() if cfg.use_stream is True and hasattr(vision, "streaming") else nullcontext()), \
                (guard.rate(limit) if hasattr(guard, "rate") else nullcontext()), \
                (executor.quick() if hasattr(executor, "quick") else nullcontext()):
            try:
                return self._loop()
            finally:
                self._log_summary()
                self._drain_reports()

    def _log_summary(self) -> None:
        ms = sorted(self._step_ms)
        if not ms:
            return
        p95, p99 = (ms[math.ceil(q * len(ms)) - 1] for q in (.95, .99))
        log.info("[D牌] 结束：刷新 %d 次、买 %d 张｜每次刷新 中位 %dms / P95 %dms / P99 %dms / 最慢 %dms"
                 "｜超过 250ms %d 次｜整窗读取 %s", self.rolls, self.bought, ms[len(ms) // 2], p95, p99, ms[-1],
                 sum(value > 250 for value in ms), dict(self.full_reads) or "无")

    def _log_step(self, what: str, t0: float, t_act: float, st: GameState) -> int:
        total = int((time.perf_counter() - t0) * 1000)
        info, ms = self._wait_info, st.raw.get("_ms", {})
        detail = f"｜核对：{info['full']}" if info.get("full") else ""
        if info.get("traits_checked"):
            detail = "｜同帧核对道具" + detail
        log.info("[D牌] %s %dms｜点击 %dms｜等新商店 %d 帧 %s｜字形命中 %s/%d%s",
                 what, total, int((t_act - t0) * 1000), info.get("polls", 0),
                 "/".join(f"{k}×{v}" for k, v in info.get("sources", Counter()).items()) or "-",
                 ms.get("glyph_hits", "-"), len(st.shop), detail)
        return total

    # ------------------------------------------------------------ 后台报告
    def _report_later(self, st: GameState, targets: list[RollTarget]) -> None:
        with self._report_cv:
            self._report_jobs.append((st, targets, self.rolls, Counter(self._ledger.owned)))
            if self._report_thread is None:
                self._report_thread = threading.Thread(target=self._report_worker, name="autoroll-report", daemon=True)
                self._report_thread.start()
            self._report_cv.notify_all()

    def _report_worker(self) -> None:
        while True:
            with self._report_cv:
                if not self._report_jobs:
                    self._report_thread = None
                    self._report_cv.notify_all()
                    return
                st, targets, rolls, extra = self._report_jobs[0]
            try:
                self._report(st, targets, rolls, extra)
            except Exception:  # noqa: BLE001 - 报告只是提示，不能拖垮 D 牌
                import logging
                logging.getLogger(__name__).exception("D 牌概率报告失败")
            with self._report_cv:
                self._report_jobs.popleft()

    def _drain_reports(self) -> None:
        """正常结束等报告写完；急停/手动停止时丢掉还没开始的报告，只等正在算的那条。"""
        with self._report_cv:
            if self.stopped:
                while len(self._report_jobs) > 1:
                    self._report_jobs.pop()
            self._report_cv.wait_for(lambda: self._report_thread is None)

    def _shop_read(self, traits: bool = False, *, traits_if_names: list[str | None] | None = None) -> GameState:
        """只保证商店/金币/刷新费是新画面；不推送界面，由调用方推送稳定的那一帧。"""
        vision = self.ctx.vision
        if traits_if_names is not None:
            st = vision.read_shop(traits_if_names=traits_if_names)
        else:
            st = vision.read_shop(traits=True) if traits else vision.read_shop()
        if st.raw.get("_ms", {}).get("shop_only") is not True:
            self._ledger = Ledger()    # 后端退回完整读取，新棋盘已经包含确认过的购买
            self._last_inventory_roll = self.rolls
        return st

    def _recheck_unsure(self, st: GameState) -> GameState:
        """快速读有认不准的卡：再快速读一帧并读商店羁绊行（区分道具卡），代替完整读取。
        仍认不准的卡名记进 _still_unsure，与完整读取后的处理相同。"""
        self.full_reads["认不准·补读羁绊"] += 1
        t0 = time.perf_counter()
        new = self._shop_read(traits=True)
        unsure = [s.name for s in st.shop if s and s.unsure and not s.item and s.name not in self._still_unsure]
        self._wait_info["full"] = f"认不准·补读羁绊 {(time.perf_counter() - t0) * 1000:.0f}ms {'/'.join(unsure)}"
        if new.shop_names != st.shop_names and None in new.shop_names:
            return self._full_read("有认不准的卡")                  # 画面又变了且没放完：稳妥起见完整读取
        self._still_unsure.update(s.name for s in new.shop if s and s.unsure and not s.item)
        self.sink.on_state(new)
        return new

    def _needs_full_read(self, st: GameState) -> str | None:
        """快速读之后要不要补完整读取；要的话返回原因。"""
        ms = st.raw.get("_ms", {})
        if ms.get("shop_only") is not True and not ms.get("roll_checkpoint"):
            return None
        if not st.shop_open:
            return "商店关闭"
        if self.rolls - self._last_inventory_roll >= FULL_READ_EVERY:
            return "定期核对"
        if self._fresh_unsure(st):
            return "有认不准的卡"
        return None

    def _loop(self) -> str:
        st = self._full_read("开局")
        targets = self.resolve_targets(st)
        if not targets:
            return "没有目标卡（请导入当前建议阵容，或手动指定）"
        self.sink.on_log("D 牌目标：" + "、".join(f"{t.name}{t.star}星" for t in targets)
                         + f"，保留 {self.keep_gold} 金，最多刷新 {self.max_rolls} 次")
        self.sink.on_mode_changed()
        self._report_later(st, targets)

        buy_stalls = gold_misses = reroll_stalls = 0
        while not self.stopped:
            if not st.can_act:
                return f"离开可操作阶段（{st.phase.value}）"
            if st.gold is not None and not self._money(st.gold):
                return "金币读数无效，已停止"
            if self._money(st.gold):
                gold_misses = 0
            need = self._need(st, targets)
            if not need:
                if self._ledger:            # 本地记账说凑齐了：先完整读取核实
                    st = self._full_read("核实凑齐")
                    continue
                return f"目标全部凑齐，共刷新 {self.rolls} 次、买 {self.bought} 张"

            for slot in st.shop:
                if slot and need.get(slot.name, 0) and self._cost(slot) is None:
                    return f"目标卡成本未知或无效：{slot.name}，已停止"
            buys = self._buys(st, need)
            if buys:
                before_gold = st.gold
                before = st.shop_names
                plan, spent = self._plan, sum(self._cost(st.shop[b.slot]) for b in buys)
                expected = before.copy()
                for buy in buys:
                    expected[buy.slot] = None

                def paid_and_empty(new):
                    return (new.raw.get("_ms", {}).get("shop_only") is True and new.can_act
                            and self._money(new.gold) and new.gold == before_gold - spent
                            and new.shop_names == expected)

                t0 = time.perf_counter()
                self._wait_info = {}
                self.act(buys)
                t_act = time.perf_counter()
                new, _ = self._wait_shop(lambda new: new.shop_names != before or self._spent(before_gold, new),
                                         confirmed=paid_and_empty, allow_empty=True)
                if paid_and_empty(new):
                    self._log_step(f"买 {len(buys)} 张", t0, t_act, new)
                    self._ledger.add(plan)
                    st = new
                    buy_stalls = 0
                    self.bought += len(buys)
                    self.sink.on_mode_changed()
                    continue
                st = self._full_read("买卡未确认")
                self._log_step(f"买 {len(buys)} 张", t0, t_act, st)
                gold_decreased = self._spent(before_gold, st)
                if sum(self._need(st, targets).values()) < sum(need.values()) or gold_decreased:
                    buy_stalls = 0
                    self.bought += len(buys)
                else:
                    buy_stalls += 1
                    if buy_stalls >= MAX_BUY_STALLS:
                        return f"买卡未生效（连续 {MAX_BUY_STALLS} 次），已停止"
                self.sink.on_mode_changed()
                continue

            refresh = st.refresh_cost if st.refresh_cost is not None else self._refresh_cost
            if st.gold is None:
                gold_misses += 1
                if gold_misses >= MAX_GOLD_MISSES:
                    return f"连续 {MAX_GOLD_MISSES} 帧读不到金币，已停止"
                st = self._full_read("读不到金币")
                continue
            if not self._money(refresh):
                return "刷新成本未知或无效，已停止"
            if st.gold - refresh < self.keep_gold:
                return f"金币到保留线（剩 {st.gold}），共刷新 {self.rolls} 次"
            if self.rolls >= self.max_rolls:
                return f"达到最大刷新次数 {self.max_rolls}"

            before = st.shop_names
            before_gold = st.gold
            t0 = time.perf_counter()
            self._wait_info = {}
            self.act([Reroll()])
            t_act = time.perf_counter()
            self.rolls += 1
            self.sink.on_mode_changed()
            st = self._wait_new_shop(before, before_gold)
            gold_decreased = self._spent(before_gold, st)
            if reason := self._needs_full_read(st):
                if reason == "有认不准的卡" and getattr(self.ctx.vision, "shop_traits_read", False) is True:
                    st = self._recheck_unsure(st)
                    reason = self._needs_full_read(st)
                if reason:
                    st = self._full_read(reason)
                gold_decreased = gold_decreased or self._spent(before_gold, st)
            self._step_ms.append(self._log_step(f"第 {self.rolls} 次刷新", t0, t_act, st))
            if st.shop_names == before and not gold_decreased:
                reroll_stalls += 1
                if reroll_stalls >= MAX_REROLL_STALLS:
                    return f"刷新未生效（连续 {MAX_REROLL_STALLS} 次），已停止"
            else:
                reroll_stalls = 0
            self._report_later(st, targets)
        return "已停止"

    def _buys(self, st: GameState, need: dict[str, int]) -> list[BuyShop]:
        if not self._money(st.gold):
            return []
        gold = st.gold
        ledger = self._ledger
        free = st.bench_free + ledger.free
        owned = st.owned_copies() + Counter()
        owned.update(ledger.owned)
        bench1 = Counter(u.name for u in st.bench if u.known and u.star == 1)
        bench1.update(ledger.bench1)
        start_free, start_owned, start_bench1 = free, Counter(owned), Counter(bench1)
        left = dict(need)
        out = []
        for i, s in enumerate(st.shop):
            if not s or left.get(s.name, 0) <= 0:
                continue
            cost = self._cost(s)
            if cost is None or s.item or s.unsure:
                continue
            merges = owned.get(s.name, 0) % 3 == 2      # 买下直接合成，不占格子
            if gold - cost < self.keep_gold or (free <= 0 and not merges):
                continue
            if self._cfg.buy_pairs_only and owned.get(s.name, 0) == 0 and \
                    sum(1 for x in st.shop if x and x.name == s.name) < 2:
                continue
            out.append(BuyShop(i))
            gold -= cost
            left[s.name] -= 1
            owned[s.name] += 1
            if merges:
                if bench1[s.name] >= 2:
                    free += 1
                    bench1[s.name] -= 2
            else:
                free -= 1
                bench1[s.name] += 1
        owned.subtract(start_owned)
        bench1.subtract(start_bench1)
        self._plan = Ledger(Counter({k: v for k, v in owned.items() if v}),
                            Counter({k: v for k, v in bench1.items() if v}), free - start_free)
        return out

    @staticmethod
    def _money(value):
        return isinstance(value, Real) and not isinstance(value, bool) and value >= 0 and value < float('inf') and int(value) == value

    def _cost(self, slot):
        hero = self.ctx.db.hero(slot.name)
        value = slot.cost if slot.cost is not None else hero.cost if hero else None
        return int(value) if self._money(value) and value > 0 else None

    @property
    def status(self):
        return {'targets': [{'name': t.name, 'star': t.star} for t in (self._resolved_targets if self._resolved_targets is not None else self.targets or [])],
                'keep': self.keep_gold, 'max_rolls': self.max_rolls, 'rolls': self.rolls, 'bought': self.bought}

    @classmethod
    def _spent(cls, before_gold, st: GameState) -> bool:
        return cls._money(before_gold) and cls._money(st.gold) and st.gold < before_gold

    def _wait_shop(self, changed, confirmed, *, allow_empty: bool = False) -> tuple[GameState, bool]:
        """快速轮询商店直到 changed(新帧) 成立且连续两帧卡名一致（刷新后还要求没有空格，
        防止入场动画没放完）；confirmed(新帧) 能独立确认这笔操作时一帧即可。
        返回最后一帧，以及是否因时间或帧数耗尽而退出。"""
        deadline = time.monotonic() + SHOP_WAIT_S
        previous_names = traits_if_names = None
        stable_frames = 0
        timed_out = False
        st = None
        sources = self._wait_info.setdefault("sources", Counter())
        due = not allow_empty and self.rolls - self._last_inventory_roll >= FULL_READ_EVERY
        check_traits = (not allow_empty and not due
                        and getattr(self.ctx.vision, "shop_traits_on_match", False) is True)
        checkpoint = getattr(self.ctx.vision, "read_roll_checkpoint", None) if due else None
        check_next = False
        for poll in range(1, MAX_SHOP_POLLS + 1):
            if check_next:
                t0 = time.perf_counter()
                st = checkpoint()
                self._wait_info["full"] = f"定期核对 {(time.perf_counter() - t0) * 1000:.0f}ms"
                self.full_reads["定期核对"] += 1
                self._ledger = Ledger()     # 已从本帧重新识别棋盘和备战席
                checkpoint = None          # 若核对帧里商店又变了，等画面稳定后走完整读取
            else:
                st = self._shop_read(traits_if_names=traits_if_names)
            ms = st.raw.get("_ms", {})
            self._wait_info["polls"] = self._wait_info.get("polls", 0) + 1
            sources[ms.get("source", "完整")] += 1
            if self.stopped or (check_next and not st.can_act):
                break
            names = st.shop_names
            checked = check_next
            checkpoint_changed = checked and names != previous_names
            if checkpoint_changed:
                self._wait_info["checkpoint_changed"] = True
            check_next = False
            if traits_if_names is not None and names == traits_if_names and ms.get("traits") is True and st.shop_open:
                self._still_unsure.update(s.name for s in st.shop if s and s.unsure and not s.item)
                self._wait_info["traits_checked"] = True
                break
            traits_if_names = None
            if changed(st) and not checkpoint_changed:
                complete = allow_empty or (len(names) == 5 and None not in names)
                stable_frames = stable_frames + 1 if names == previous_names else 1
                required = 3 if self._fresh_unsure(st) else 2
                if complete:
                    ready = confirmed(st) or stable_frames >= required
                    if checkpoint and (ready or stable_frames + 1 >= required):
                        check_next = True
                    elif ready:
                        if checked:
                            self._last_inventory_roll = self.rolls
                        break
                    elif stable_frames == 2 and check_traits:
                        traits_if_names = names
                previous_names = names
            else:
                previous_names, stable_frames = None, 0
            if poll == MAX_SHOP_POLLS or time.monotonic() >= deadline:
                timed_out = True
                log.info("[D牌] 等新商店超时，已读 %d 帧：%s", poll, names)
                break
            self.sleep(SHOP_POLL_S)
        self.sink.on_state(st)
        return st, timed_out

    def _fresh_unsure(self, st: GameState) -> bool:
        ms = st.raw.get("_ms", {})
        return (ms.get("shop_only") is True or ms.get("roll_checkpoint") is True) and any(
            s and s.unsure and not s.item and s.name not in self._still_unsure for s in st.shop)

    def _wait_new_shop(self, before: list[str | None], before_gold=None) -> GameState:
        """刷新后等卡名真的换了（视觉有延迟、卡片有入场动画）。只扣了金币不算：画面可能金币先变、
        卡还是旧的；新商店碰巧与旧商店完全相同时等到超时，由调用方按扣金判定刷新生效。"""
        def fully_replaced(st):
            # 原格还显示同名卡时可能是新旧卡混在一帧里；即使全命中字形，也要再确认一帧。
            return (st.can_act and len(st.shop) == len(before) == 5 and st.raw.get("_ms", {}).get("glyph_hits") == 5
                    and (before_gold is None or self._spent(before_gold, st))
                    and all(old != new for old, new in zip(before, st.shop_names))
                    and not self._fresh_unsure(st))

        st, timed_out = self._wait_shop(lambda st: st.shop_names != before, confirmed=fully_replaced)
        ms = st.raw.get("_ms", {})
        if (timed_out and not self.stopped and (ms.get("shop_only") is True or ms.get("roll_checkpoint"))
                and (st.shop_names != before or self._spent(before_gold, st) or self._wait_info.get("checkpoint_changed"))):
            return self._full_read("刷新画面未稳定")
        return st

    def _report(self, st: GameState, targets: list[RollTarget], rolls: int | None = None,
                extra: Counter | None = None) -> None:
        rolls = self.rolls if rolls is None else rolls
        need = self.need(st, targets, extra)
        if not need:
            return
        pool = self.ctx.advisor.pool(st, self.ctx.extra_taken)
        level = st.level or 1
        odds = [p / 100 for p in st.odds] if st.odds and sum(st.odds) else None
        p_any = any_hit_per_roll(pool, list(need), level, odds)
        reused = ""
        if (self._sim_rate is None or need != self._sim_need
                or rolls - self._sim_roll >= REPORT_SIM_EVERY):
            gold = int(st.gold) if self._money(st.gold) else 0
            sim = simulate_rolldown(pool, need, gold, level, self.keep_gold, sims=600, odds=odds)
            self._sim_rate = sim.all_hit_rate
            self._sim_need = dict(need)
            self._sim_roll = rolls
        else:
            reused = f"（沿用第 {self._sim_roll} 次）"
        self.sink.on_log(
            f"第 {rolls} 次刷新｜金 {st.gold}｜还缺 " + "、".join(f"{n}×{k}" for n, k in need.items())
            + f"｜下次刷新出现任一目标 {p_any:.0%}｜D 到 {self.keep_gold} 金全部凑齐 {self._sim_rate:.0%}{reused}")
