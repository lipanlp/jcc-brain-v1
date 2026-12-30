"""自动 D 牌的无进展保护与同批合成容量；不碰真实屏幕或鼠标。"""
import pytest

from jccbrain.actuator.actions import BuyShop, Reroll
from jccbrain.actuator.executor import DryRunExecutor
from jccbrain.actuator.layout import Layout
from jccbrain.actuator.safety import SafetyGuard
from jccbrain.core.models import GameState
from jccbrain.core.settings import Settings
from jccbrain.engine.advisor import HeuristicAdvisor
from jccbrain.modes.autoroll import (
    FULL_READ_EVERY,
    MAX_BUY_STALLS,
    MAX_SHOP_POLLS,
    MAX_GOLD_MISSES,
    MAX_REROLL_STALLS,
    AutoRollMode,
    RollTarget,
)
from jccbrain.modes.base import ModeSink
from jccbrain.vision.base import VisionProvider

from conftest import make_state

TARGET = "绯红树怪"
SECOND = "奥恩"


def snapshot(shop=(), *, gold=20, bench=(), board=()):
    return GameState.from_dict(make_state(
        gold=gold, level=5,
        shop={"open": True, "slots": [{"name": name, "cost": 1} if name else None for name in shop]},
        bench=[{"slot": i, "name": name, "star": star} for i, (name, star) in enumerate(bench)],
        board=[{"name": name, "star": star} for name, star in board],
    ))


def occupied(count):
    """未识别的其他单位仍占备战席，且不会与目标卡合成。"""
    return [(f"?{i}", 1) for i in range(count)]


class ScriptedVision(VisionProvider):
    """预设画面序列，尾帧保持不变；忽略点击以构造丢失/延迟反馈。

    完整读取每次换下一帧；快速读商店只在点击后的第一次换帧（画面对点击作出反应），
    其余快速读看到的仍是当前画面。read_count 只数完整读取。
    """

    name = "scripted-autoroll"

    def __init__(self, frames):
        self.frames = list(frames)
        self.read_count = self.shop_reads = self.frames_used = 0
        self.acted = False
        self.current = None

    def _next(self):
        self.frames_used += 1
        assert self.frames_used <= 64, "模式未在有限读取内停止"
        self.acted = False
        self.current = self.frames[min(self.frames_used - 1, len(self.frames) - 1)]
        return self.current

    def read(self, fresh=True):
        self.read_count += 1
        return self._next()

    def read_shop(self, traits=False):
        self.shop_reads += 1
        assert self.shop_reads <= 2000, "快速读商店没有上限"
        return self._next() if self.acted or self.current is None else self.current


class FakeCtx:
    def __init__(self, db, rules, vision):
        self.settings = Settings()
        self.db, self.rules, self.vision = db, rules, vision
        self.guard = SafetyGuard(max_actions_per_sec=1000, failsafe_corner=False)
        self.executor = DryRunExecutor(Layout(), self.guard, delay_s=0)
        self.executor.listeners.append(lambda action, real: setattr(vision, "acted", True))
        self.advisor = HeuristicAdvisor(db, rules)
        self.extra_taken = {}


@pytest.fixture
def make_mode(db, rules, monkeypatch):
    monkeypatch.setattr("jccbrain.modes.autoroll.SHOP_POLL_S", 0)

    def build(frames, *, targets=None, max_rolls=10, config=None):
        vision = ScriptedVision(frames)
        ctx = FakeCtx(db, rules, vision)
        for key, value in (config or {}).items():
            setattr(ctx.settings.autoroll, key, value)
        mode = AutoRollMode(ctx, ModeSink(), targets or [RollTarget(TARGET, 2)],
                            keep_gold=0, max_rolls=max_rolls)
        # 这里只测控制流；实际概率报告由原有 runtime 测试和离线基准覆盖。
        monkeypatch.setattr(mode, "_report", lambda *args: None)
        return mode, vision
    return build


def test_ignored_buy_stops_after_bounded_batches(make_mode):
    st = snapshot([TARGET, TARGET], bench=[(TARGET, 1)])
    mode, vision = make_mode([st])

    assert mode.loop() == f"买卡未生效（连续 {MAX_BUY_STALLS} 次），已停止"
    assert mode.ctx.executor.history == [BuyShop(0), BuyShop(1)] * MAX_BUY_STALLS
    assert mode.bought == 0 and mode.rolls == 0
    assert vision.read_count == MAX_BUY_STALLS + 1


def test_unknown_gold_after_buy_is_not_payment(make_mode):
    known = snapshot([TARGET])
    unknown = snapshot([TARGET], gold=None)
    mode, _ = make_mode([known, unknown, known, unknown])

    assert "买卡未生效" in mode.loop()
    assert mode.ctx.executor.history == [BuyShop(0)] * MAX_BUY_STALLS
    assert mode.bought == 0


@pytest.mark.parametrize("evidence", ["gold", "owned"])
def test_effective_buy_resets_stalls_and_counts_only_effective_batch(make_mode, evidence):
    before = snapshot([TARGET])
    after = snapshot([TARGET], gold=19 if evidence == "gold" else 20,
                     bench=[(TARGET, 1)] if evidence == "owned" else [])
    # 每批买卡：点击后快速读一帧 + 完整读取一帧。
    frames = [before] * (1 + 2 * (MAX_BUY_STALLS - 1)) + [after] * (2 * (MAX_BUY_STALLS + 1))
    mode, _ = make_mode(frames)

    assert "买卡未生效" in mode.loop()
    assert len(mode.ctx.executor.history) == 2 * MAX_BUY_STALLS
    assert mode.bought == 1


def test_owned_progress_counts_even_when_new_gold_is_unknown(make_mode):
    before = snapshot([TARGET])
    after = snapshot(gold=None, bench=[(TARGET, 1)])
    mode, _ = make_mode([before, after], targets=[RollTarget(TARGET, 1)])

    assert "目标全部凑齐" in mode.loop()
    assert mode.bought == 1 and mode.rolls == 0


def test_unknown_gold_stops_after_bounded_reads(make_mode):
    mode, vision = make_mode([snapshot(gold=None)])

    assert mode.loop() == f"连续 {MAX_GOLD_MISSES} 帧读不到金币，已停止"
    assert vision.read_count <= MAX_GOLD_MISSES + 2
    assert mode.ctx.executor.history == []


def test_known_gold_resets_misses_even_when_it_enters_buy_branch(make_mode):
    unknown = snapshot([TARGET], gold=None)
    known = snapshot([TARGET])
    bought_but_unknown = snapshot(gold=None, bench=[(TARGET, 1)])
    frames = [unknown] * (MAX_GOLD_MISSES - 1) + [known]
    frames += [bought_but_unknown] * MAX_GOLD_MISSES
    mode, vision = make_mode(frames)

    assert "读不到金币" in mode.loop()
    assert vision.read_count == 2 * MAX_GOLD_MISSES
    assert mode.ctx.executor.history == [BuyShop(0)]
    assert mode.bought == 1


def test_ignored_reroll_stops_and_counts_sent_clicks(make_mode):
    mode, vision = make_mode([snapshot()])

    assert mode.loop() == f"刷新未生效（连续 {MAX_REROLL_STALLS} 次），已停止"
    assert mode.rolls == MAX_REROLL_STALLS
    assert mode.ctx.executor.history == [Reroll()] * MAX_REROLL_STALLS
    # 刷新后只快速读商店，每次至多 MAX_SHOP_POLLS 帧；不做完整读取。
    assert vision.read_count == 1
    assert vision.shop_reads == MAX_SHOP_POLLS * MAX_REROLL_STALLS


def test_unknown_gold_after_reroll_does_not_prove_progress(make_mode):
    known, unknown = snapshot(), snapshot(gold=None)
    frames = [known] + [unknown, known] * MAX_REROLL_STALLS
    mode, _ = make_mode(frames)

    assert "刷新未生效" in mode.loop()
    assert mode.rolls == MAX_REROLL_STALLS
    assert mode.ctx.executor.history == [Reroll()] * MAX_REROLL_STALLS


def test_same_shop_with_gold_spent_continues_to_roll_limit(make_mode):
    rolls = MAX_REROLL_STALLS + 1
    frames = [snapshot()] + [snapshot(gold=20 - i * 2) for i in range(1, rolls + 1)]
    mode, _ = make_mode(frames, max_rolls=rolls)

    assert mode.loop() == f"达到最大刷新次数 {rolls}"
    assert mode.rolls == rolls
    assert mode.ctx.executor.history == [Reroll()] * rolls


@pytest.mark.parametrize("evidence", ["shop", "gold"])
def test_effective_reroll_resets_consecutive_stalls(make_mode, evidence):
    before = snapshot([SECOND])
    after = snapshot(["苍蓝哨戒"] if evidence == "shop" else [SECOND],
                     gold=18 if evidence == "gold" else 20)
    frames = [before] * MAX_REROLL_STALLS + [after] * (1 + MAX_REROLL_STALLS)
    mode, _ = make_mode(frames)

    assert "刷新未生效" in mode.loop()
    assert mode.rolls == 2 * MAX_REROLL_STALLS
    assert mode.ctx.executor.history == [Reroll()] * (2 * MAX_REROLL_STALLS)


def test_full_bench_merge_frees_room_for_second_target_in_same_batch(make_mode):
    st = snapshot([TARGET, SECOND], bench=[(TARGET, 1)] * 2 + occupied(7))
    targets = [RollTarget(TARGET, 2), RollTarget(SECOND, 2)]
    mode, _ = make_mode([st], targets=targets)

    assert st.bench_free == 0
    assert mode._buys(st, mode.need(st, targets)) == [BuyShop(0), BuyShop(1)]


@pytest.mark.parametrize("bench_ones", [0, 1])
def test_merge_with_board_copies_does_not_invent_bench_space(make_mode, bench_ones):
    st = snapshot([TARGET, SECOND],
                  bench=[(TARGET, 1)] * bench_ones + occupied(9 - bench_ones),
                  board=[(TARGET, 1)] * (2 - bench_ones))
    targets = [RollTarget(TARGET, 2), RollTarget(SECOND, 2)]
    mode, _ = make_mode([st], targets=targets)

    assert mode._buys(st, mode.need(st, targets)) == [BuyShop(0)]


def test_newly_bought_copy_participates_in_same_batch_merge(make_mode):
    st = snapshot([TARGET, TARGET, SECOND], bench=[(TARGET, 1)] + occupied(7))
    targets = [RollTarget(TARGET, 2), RollTarget(SECOND, 2)]
    mode, _ = make_mode([st], targets=targets)

    assert st.bench_free == 1
    assert mode._buys(st, mode.need(st, targets)) == [BuyShop(0), BuyShop(1), BuyShop(2)]


class ReportSink(ModeSink):
    def __init__(self):
        self.logs = []

    def on_log(self, text):
        self.logs.append(text)


@pytest.fixture
def make_reporting_mode(db, rules, monkeypatch):
    from jccbrain.modes import autoroll

    monkeypatch.setattr(autoroll, "SHOP_POLL_S", 0)

    simulate = autoroll.simulate_rolldown

    def build(frames, *, max_rolls=10):
        vision = ScriptedVision(frames)
        sink = ReportSink()
        mode = AutoRollMode(FakeCtx(db, rules, vision), sink, [RollTarget(TARGET, 2)],
                            keep_gold=0, max_rolls=max_rolls)
        simulations = []
        # 报告平时在后台线程；这里同步执行，按刷新次数核对蒙特卡洛节奏。
        monkeypatch.setattr(mode, "_report_later", lambda st, targets: mode._report(st, targets, mode.rolls))

        def counted_simulate(*args, **kwargs):
            assert kwargs["sims"] == 600
            simulations.append((mode.rolls, dict(args[1])))
            return simulate(*args, **kwargs, seed=1)

        monkeypatch.setattr(autoroll, "simulate_rolldown", counted_simulate)
        return mode, sink, simulations

    return build


def test_nine_empty_refreshes_simulate_only_initially_and_at_five(make_reporting_mode, monkeypatch):
    from jccbrain.modes import autoroll

    # 商店始终为空但刷新确实扣金；每次刷新点击后换一帧。
    frames = [snapshot(gold=50)] + [snapshot(gold=50 - 2 * roll) for roll in range(1, 10)]
    mode, sink, simulations = make_reporting_mode(frames, max_rolls=9)
    any_hit = autoroll.any_hit_per_roll
    hit_reports = []

    def counted_any_hit(*args, **kwargs):
        hit_reports.append(mode.rolls)
        return any_hit(*args, **kwargs)

    monkeypatch.setattr(autoroll, "any_hit_per_roll", counted_any_hit)

    assert mode.loop() == "达到最大刷新次数 9"
    assert mode.ctx.executor.history == [Reroll()] * 9
    assert mode.bought == 0
    # 初始第 0 次算一次，第 5 次算一次；尚未到第 10 次，共 1 + 9 // 5 == 2 次。
    assert simulations == [(0, {TARGET: 3}), (5, {TARGET: 3})]
    assert hit_reports == list(range(10))
    assert sink.logs[-1].endswith("（沿用第 5 次）")


def test_report_after_purchase_recalculates_changed_need(make_reporting_mode):
    frames = [snapshot(), snapshot([TARGET], gold=18),
              snapshot(gold=17, bench=[(TARGET, 1)]),
              snapshot([SECOND], gold=15, bench=[(TARGET, 1)])]
    mode, sink, simulations = make_reporting_mode(frames, max_rolls=2)

    assert mode.loop() == "达到最大刷新次数 2"
    assert mode.ctx.executor.history == [Reroll(), BuyShop(0), Reroll()]
    assert mode.bought == 1
    assert simulations == [(0, {TARGET: 3}), (2, {TARGET: 2})]
    assert "还缺 绯红树怪×2" in sink.logs[-1]
    assert "沿用第" not in sink.logs[-1]


def test_background_reports_keep_order_and_roll_snapshot_and_finish_before_return(db, rules, monkeypatch):
    import threading

    monkeypatch.setattr("jccbrain.modes.autoroll.SHOP_POLL_S", 0)
    frames = [snapshot(gold=20)] + [snapshot(gold=20 - 2 * roll) for roll in range(1, 4)]
    vision = ScriptedVision(frames)
    sink = ReportSink()
    mode = AutoRollMode(FakeCtx(db, rules, vision), sink, [RollTarget(TARGET, 2)], keep_gold=0, max_rolls=3)
    report = mode._report
    threads = set()

    def slow_report(st, targets, rolls=None, extra=None):
        threads.add(threading.current_thread().name)
        report(st, targets, rolls, extra)

    monkeypatch.setattr(mode, "_report", slow_report)

    assert mode.loop() == "达到最大刷新次数 3"
    assert threads == {"autoroll-report"}
    assert [line.split("｜")[0] for line in sink.logs if line.startswith("第")] == [
        "第 0 次刷新", "第 1 次刷新", "第 2 次刷新", "第 3 次刷新"]
    assert mode._report_thread is None


def test_reused_report_marks_original_roll_even_when_rate_is_zero(make_reporting_mode):
    st = snapshot(gold=0)
    mode, sink, simulations = make_reporting_mode([st])

    mode._report(st, mode.targets)
    assert sink.logs[-1].endswith("全部凑齐 0%")
    mode.rolls = 1
    mode._report(st, mode.targets)

    assert simulations == [(0, {TARGET: 3})]
    assert sink.logs[-1].endswith("全部凑齐 0%（沿用第 0 次）")


def test_completed_targets_skip_report_and_simulation(make_reporting_mode, monkeypatch):
    st = snapshot(bench=[(TARGET, 2)])
    mode, sink, simulations = make_reporting_mode([st])

    def unexpected_pool(*args, **kwargs):
        pytest.fail("目标已凑齐时不应构建概率报告")

    monkeypatch.setattr(mode.ctx.advisor, "pool", unexpected_pool)
    mode._report(st, mode.targets)

    assert simulations == []
    assert sink.logs == []


@pytest.mark.parametrize("ending", ["complete", "stopped", "error"])
def test_autoroll_interval_is_active_during_reads_and_restored_on_exit(make_mode, monkeypatch, ending):
    mode, vision = make_mode([snapshot(bench=[(TARGET, 2)])], config={"read_interval_ms": 137})
    observed = []
    read = vision.read

    def checked_read(fresh=True):
        observed.append(vision.interval_override_s)
        if ending == "error":
            raise RuntimeError("视觉读取失败")
        if ending == "stopped":
            mode.stop_event.set()
        return read(fresh)

    monkeypatch.setattr(vision, "read", checked_read)
    assert vision.interval_override_s is None
    if ending == "error":
        with pytest.raises(RuntimeError, match="视觉读取失败"):
            mode.loop()
    else:
        reason = mode.loop()
        assert ("目标全部凑齐" in reason) if ending == "complete" else reason == "已停止"
    assert observed == pytest.approx([.137])
    assert vision.interval_override_s is None


def test_autoroll_interval_is_restored_when_actuator_aborts(make_mode, monkeypatch):
    from jccbrain.actuator.safety import AbortError

    mode, vision = make_mode([snapshot()])

    def abort(action):
        assert vision.interval_override_s == pytest.approx(.1)
        mode.ctx.guard.stop("测试急停")
        raise AbortError("测试急停")

    monkeypatch.setattr(mode.ctx.executor, "execute", abort)
    with pytest.raises(AbortError, match="测试急停"):
        mode.loop()
    assert mode.stopped
    assert vision.interval_override_s is None


def test_autoroll_restores_callers_interval_override(make_mode, monkeypatch):
    mode, vision = make_mode([snapshot(bench=[(TARGET, 2)])])
    read = vision.read

    def checked_read(fresh=True):
        assert vision.interval_override_s == pytest.approx(.1)
        return read(fresh)

    monkeypatch.setattr(vision, "read", checked_read)
    with vision.fast_frames(.4):
        assert "目标全部凑齐" in mode.loop()
        assert vision.interval_override_s == pytest.approx(.4)
    assert vision.interval_override_s is None


def fast(state):
    """标成快速读商店得到的帧。"""
    state.raw["_ms"] = {"shop_only": True}
    return state


@pytest.mark.parametrize("item,expected", [(False, True), (True, False)])
def test_uncertain_fast_shop_triggers_full_read_except_items(make_mode, item, expected):
    mode, _ = make_mode([snapshot()])
    mode.rolls = 1
    st = fast(snapshot([TARGET]))
    st.shop[0].unsure, st.shop[0].item = True, item

    assert bool(mode._needs_full_read(st)) is expected


def test_fast_shop_full_read_triggers(make_mode):
    mode, _ = make_mode([snapshot()])
    mode.rolls = 1

    assert not mode._needs_full_read(fast(snapshot([TARGET])))
    assert not mode._needs_full_read(snapshot([TARGET]))           # 已是完整读取
    closed = fast(snapshot([TARGET]))
    closed.shop_open = False
    assert mode._needs_full_read(closed)
    mode.rolls = FULL_READ_EVERY
    check_due = fast(snapshot([TARGET]))
    check_due.shop[0].unsure = True
    assert mode._needs_full_read(check_due) == "定期核对"


def test_new_shop_waits_for_two_identical_full_frames(make_mode):
    old = snapshot([SECOND] * 5)
    blank = snapshot([TARGET, None, None, None, None])
    new = snapshot([TARGET] * 5)
    frames = iter([blank, blank, new, new])
    mode, vision = make_mode([old])
    vision.read_shop = lambda: next(frames)

    assert mode._wait_new_shop(old.shop_names) is new


def test_new_shop_fully_from_glyph_cache_needs_one_frame(make_mode):
    old = snapshot([SECOND] * 5)
    partial = fast(snapshot([TARGET] * 5))
    partial.raw["_ms"]["glyph_hits"] = 4
    cached = fast(snapshot([TARGET] * 5))
    cached.raw["_ms"]["glyph_hits"] = 5
    later = snapshot(["苍蓝哨戒"] * 5)
    mode, vision = make_mode([old])

    frames = iter([cached, later])
    vision.read_shop = lambda: next(frames)
    assert mode._wait_new_shop(old.shop_names) is cached

    # 卡名换了但金币还没扣：不走一帧捷径，等两帧一致。
    unpaid = fast(snapshot([TARGET] * 5, gold=20))
    unpaid.raw["_ms"]["glyph_hits"] = 5
    frames = iter([unpaid, later, later])
    vision.read_shop = lambda: next(frames)
    assert mode._wait_new_shop(old.shop_names, before_gold=20) is later

    frames = iter([partial, later, later])
    vision.read_shop = lambda: next(frames)
    assert mode._wait_new_shop(old.shop_names) is later


def test_stale_shop_with_gold_already_spent_is_not_new(make_mode):
    old = snapshot([SECOND] * 5, gold=20)
    stale = fast(snapshot([SECOND] * 5, gold=18))
    stale.raw["_ms"]["glyph_hits"] = 5
    new = snapshot([TARGET] * 5, gold=18)
    frames = iter([stale, new, new])
    mode, vision = make_mode([old])
    vision.read_shop = lambda: next(frames)

    assert mode._wait_new_shop(old.shop_names, before_gold=20) is new


@pytest.mark.parametrize("repeated", [False, True])
def test_cached_shop_with_a_card_still_in_its_old_slot_needs_another_frame(make_mode, repeated):
    old = snapshot([SECOND] * 5)
    mixed = fast(snapshot([TARGET, SECOND, TARGET, TARGET, TARGET], gold=18))
    settled = fast(snapshot(mixed.shop_names if repeated else [TARGET] * 5, gold=18))
    for st in (mixed, settled):
        st.raw["_ms"]["glyph_hits"] = 5
    mode, vision = make_mode([old])
    frames = iter([mixed, settled])
    vision.read_shop = lambda: next(frames)

    assert mode._wait_new_shop(old.shop_names, before_gold=20) is settled
    assert mode._wait_info["polls"] == 2


def test_unsettled_reroll_rechecks_full_shop_before_acting_on_partial_frame(make_mode, monkeypatch):
    old = snapshot([SECOND] * 5)
    truth = snapshot([SECOND] * 5, gold=18)
    partial = fast(snapshot([TARGET, None, None, None, None], gold=18))
    mode, vision = make_mode([old, truth], max_rolls=1)
    monkeypatch.setattr("jccbrain.modes.autoroll.MAX_SHOP_POLLS", 2)
    vision.read_shop = lambda: partial

    assert mode.loop() == "达到最大刷新次数 1"
    assert mode.ctx.executor.history == [Reroll()] and vision.read_count == 2
    assert mode.full_reads["刷新画面未稳定"] == 1


def test_stopping_during_shop_wait_returns_after_one_read(make_mode, monkeypatch):
    st = snapshot([TARGET])
    mode, vision = make_mode([st])
    read_shop = vision.read_shop

    def stop_after_read():
        state = read_shop()
        mode.stop_event.set()
        return state

    monkeypatch.setattr(vision, "read_shop", stop_after_read)
    assert mode._wait_new_shop(snapshot([SECOND]).shop_names) is st
    assert vision.shop_reads == 1


def test_autoroll_read_interval_remains_in_validation_schema():
    from jccbrain.webui.settings_schema import _prepare, schema

    settings = Settings()
    section = next(s for s in schema(settings, full=True) if s["key"] == "autoroll")
    field = next(f for f in section["fields"] if f["key"] == "read_interval_ms")
    assert field == {"key": "read_interval_ms", "label": "D牌完整读画面间隔(ms)",
                     "type": "int", "choices": None, "value": 100}
    updated = _prepare(settings, {"autoroll": {"read_interval_ms": "175"}})
    assert updated.autoroll.read_interval_ms == 175
    assert settings.autoroll.read_interval_ms == 100


def test_removed_autoroll_option_is_ignored_in_legacy_settings(tmp_path):
    import json

    from jccbrain.webui.settings_schema import schema

    legacy_key = "stop_" + "on_hit"
    assert not hasattr(Settings().autoroll, legacy_key)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"autoroll": {legacy_key: False, "keep_gold": 3}}))

    settings = Settings.load(path)

    assert settings.autoroll.keep_gold == 3
    assert not hasattr(settings.autoroll, legacy_key)
    section = next(s for s in schema(settings, full=True) if s["key"] == "autoroll")
    assert legacy_key not in {f["key"] for f in section["fields"]}
    settings.save(path)
    assert legacy_key not in json.loads(path.read_text())["autoroll"]


@pytest.mark.parametrize("value,expected", [
    (True, 2), (False, 2), (None, 2), ("3", 2), (object(), 2),
    (-10, 1), (0, 1), (1, 1), (2, 2), (3, 3), (10, 3),
    (1.9, 1), (3.9, 3), (float("nan"), 2), (float("inf"), 2), (-float("inf"), 2),
])
def test_clamp_numeric_bounds_and_invalid_values(value, expected):
    from jccbrain.modes.autoroll import _clamp

    assert _clamp(value, 1, 3, 2) == expected


@pytest.mark.parametrize("source", ["settings", "arguments"])
@pytest.mark.parametrize("keep,rolls,expected_keep,expected_rolls", [
    (-1, -10, 0, 0), (5000, 10000, 100, 200),
    (True, False, 0, 30), ("3", "5", 0, 30), (None, None, 0, 30),
])
def test_constructor_clamps_settings_and_explicit_arguments(
        db, rules, source, keep, rolls, expected_keep, expected_rolls):
    ctx = FakeCtx(db, rules, ScriptedVision([snapshot()]))
    kwargs = {}
    if source == "settings":
        ctx.settings.autoroll.keep_gold = keep
        ctx.settings.autoroll.max_rolls = rolls
    else:
        kwargs = {"keep_gold": keep, "max_rolls": rolls}

    mode = AutoRollMode(ctx, ModeSink(), [RollTarget(TARGET, 2)], **kwargs)

    assert mode.keep_gold == expected_keep
    assert mode.max_rolls == expected_rolls


def test_explicit_constructor_values_override_invalid_settings(db, rules):
    ctx = FakeCtx(db, rules, ScriptedVision([snapshot()]))
    ctx.settings.autoroll.keep_gold = -1
    ctx.settings.autoroll.max_rolls = None

    mode = AutoRollMode(ctx, ModeSink(), keep_gold=7, max_rolls=9)

    assert (mode.keep_gold, mode.max_rolls) == (7, 9)
    assert ctx.settings.autoroll.keep_gold == -1
    assert ctx.settings.autoroll.max_rolls is None


def automatic_target_mode(make_mode, monkeypatch, setting_star, hero_star=None):
    from types import SimpleNamespace

    from jccbrain.data.models import CompHero

    mode, _ = make_mode([snapshot()], config={"target_star": setting_star})
    mode.targets = None
    hero = CompHero("test", TARGET, 1, is_carry=True, star_target=hero_star)
    advice = SimpleNamespace(target=SimpleNamespace(comp=SimpleNamespace(heroes=[hero])))
    monkeypatch.setattr(mode, "advise", lambda state: advice)
    return mode


@pytest.mark.parametrize("setting_star,expected", [
    (5, 3), (0, 1), (-1, 1), (None, 2), (True, 2), ("3", 2),
])
def test_automatic_target_star_uses_clamped_settings(make_mode, monkeypatch, setting_star, expected):
    mode = automatic_target_mode(make_mode, monkeypatch, setting_star)

    assert mode.resolve_targets(snapshot()) == [RollTarget(TARGET, expected)]


@pytest.mark.parametrize("hero_star,expected", [
    (5, 3), (0, 3), (-1, 3), (None, 3), (1, 1), (2, 2), (3, 3),
])
def test_comp_star_is_preserved_or_falls_back_to_clamped_setting(make_mode, monkeypatch, hero_star, expected):
    mode = automatic_target_mode(make_mode, monkeypatch, 5, hero_star)

    assert mode.resolve_targets(snapshot()) == [RollTarget(TARGET, expected)]


@pytest.mark.parametrize("star", [5, 0, -1, None, "2", 2.5])
def test_invalid_manual_target_stops_before_read_or_action(make_mode, star):
    mode, vision = make_mode([snapshot()], targets=[RollTarget(TARGET, star)])

    assert mode.loop() == f"目标星级无效：{TARGET}{star}星"
    assert mode.ctx.executor.history == []
    assert vision.read_count == 0
    assert vision.interval_override_s is None


@pytest.mark.parametrize("interval_ms,expected", [(-1, 0.), (5000, 1.)])
def test_read_interval_is_clamped_only_for_current_run(make_mode, monkeypatch, interval_ms, expected):
    mode, vision = make_mode([snapshot(bench=[(TARGET, 2)])], config={"read_interval_ms": interval_ms})
    read = vision.read

    def checked_read(fresh=True):
        assert vision.interval_override_s == expected
        return read(fresh)

    monkeypatch.setattr(vision, "read", checked_read)

    assert "目标全部凑齐" in mode.loop()
    assert vision.interval_override_s is None
    assert mode.ctx.settings.autoroll.read_interval_ms == interval_ms


@pytest.mark.parametrize("interval_ms", [None, 80, 0])
def test_cli_interval_override_is_temporary(monkeypatch, tmp_path, interval_ms):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from jccbrain import cli, modes

    path = tmp_path / "settings.json"
    settings = Settings()
    settings.autoroll.read_interval_ms = 137
    settings.save(path)
    saved = path.read_bytes()
    ctx = SimpleNamespace(settings=Settings.load(path))
    ctx.settings.save = Mock()
    mode = object()
    constructor = Mock(return_value=mode)
    runner = Mock(return_value=0)
    monkeypatch.setattr(cli, "_ctx", lambda args: ctx)
    monkeypatch.setattr(modes, "AutoRollMode", constructor)
    monkeypatch.setattr(cli, "_run_mode", runner)
    argv = ["autoroll", "--target", f"{TARGET}=3", "--keep", "7", "--max-rolls", "9"]
    if interval_ms is not None:
        argv += ["--read-interval-ms", str(interval_ms)]
    args = cli.build_parser().parse_args(argv)

    assert args.func(args) == 0

    assert ctx.settings.autoroll.read_interval_ms == (137 if interval_ms is None else interval_ms)
    assert constructor.call_args.args[0] is ctx
    assert constructor.call_args.args[2:] == ([RollTarget(TARGET, 3)], 7, 9)
    constructor.assert_called_once()
    runner.assert_called_once_with(ctx, mode)
    ctx.settings.save.assert_not_called()
    assert path.read_bytes() == saved
    assert Settings.load(path).autoroll.read_interval_ms == 137


@pytest.mark.parametrize("use_stream", [True, False])
def test_use_stream_setting_controls_vision_streaming(make_mode, use_stream):
    from contextlib import contextmanager

    mode, vision = make_mode([snapshot(bench=[(TARGET, 2)])], config={"use_stream": use_stream})
    events = []

    @contextmanager
    def streaming():
        events.append("enter")
        yield
        events.append("exit")

    vision.streaming = streaming
    assert "目标全部凑齐" in mode.loop()
    assert events == (["enter", "exit"] if use_stream else [])


def test_confirmed_buys_use_ledger_and_completion_is_verified_by_full_read(make_mode):
    # 刷新后的商店五格已到齐，这里只测购买记账与凑齐核实。
    frames = [
        snapshot([TARGET, SECOND], gold=20, bench=[(TARGET, 1)]),            # 开局完整读取
        fast(snapshot([None, SECOND], gold=19, bench=[(TARGET, 1)])),        # 买后快速读：确认
        fast(snapshot([TARGET] + [SECOND] * 4, gold=17, bench=[(TARGET, 1)])),
        fast(snapshot([None] + [SECOND] * 4, gold=16, bench=[(TARGET, 1)])), # 再买：确认
        snapshot(gold=16, bench=[(TARGET, 2)]),                              # 记账说凑齐 → 完整读取核实
    ]
    mode, vision = make_mode(frames)

    assert "目标全部凑齐" in mode.loop()
    assert mode.ctx.executor.history == [BuyShop(0), Reroll(), BuyShop(0)]
    assert mode.bought == 2
    assert vision.read_count == 2                 # 只有开局和核实两次完整读取


@pytest.mark.parametrize("delayed", [False, True])
def test_batch_buy_advances_on_first_fully_paid_matching_shop(make_mode, delayed):
    old = snapshot([TARGET, SECOND, TARGET, SECOND, SECOND])
    paid = fast(snapshot([None, SECOND, None, SECOND, SECOND], gold=18))
    pending = [fast(snapshot(old.shop_names, gold=18)),
               fast(snapshot([None, SECOND, TARGET, SECOND, SECOND], gold=18))] if delayed else []
    frames = iter([*pending, paid])
    mode, vision = make_mode([old], max_rolls=0)
    vision.read_shop = lambda: next(frames)

    assert mode.loop() == "达到最大刷新次数 0"
    assert mode.ctx.executor.history == [BuyShop(0), BuyShop(2)] and mode.bought == 2
    assert vision.read_count == 1 and mode._wait_info["polls"] == len(pending) + 1


def test_closed_shop_with_exact_deduction_does_not_confirm_a_buy(make_mode):
    closed = snapshot(gold=19)
    closed.shop_open = False
    mode, vision = make_mode([snapshot([TARGET]), closed], max_rolls=0)
    blank = fast(snapshot(gold=19))
    blank.shop_open = False
    vision.read_shop = lambda: blank

    assert "离开可操作阶段" in mode.loop()
    assert vision.read_count == 2 and mode.full_reads["买卡未确认"] == 1 and not mode._ledger


@pytest.mark.parametrize("after", [
    fast(snapshot([None, SECOND], gold=20, bench=[(TARGET, 1)])),            # 金币没扣
    fast(snapshot([None, None], gold=19, bench=[(TARGET, 1)])),              # 别的格也变了
])
def test_unconfirmed_buy_falls_back_to_full_read(make_mode, after):
    frames = [snapshot([TARGET, SECOND], gold=20, bench=[(TARGET, 1)]), after,
              snapshot([None, SECOND], gold=19, bench=[(TARGET, 1)] * 2)]
    mode, vision = make_mode(frames, max_rolls=0)

    assert "达到最大刷新次数" in mode.loop()
    assert vision.read_count == 2 and not mode._ledger
    assert mode.bought == 1


def test_buy_plan_records_merge_and_freed_bench_slot(make_mode):
    st = snapshot([TARGET, SECOND], bench=[(TARGET, 1)] * 2 + occupied(7))
    mode, _ = make_mode([st], targets=[RollTarget(TARGET, 2), RollTarget(SECOND, 2)])

    assert mode._buys(st, mode._need(st, mode.targets)) == [BuyShop(0), BuyShop(1)]
    assert mode._plan.owned == {TARGET: 1, SECOND: 1}
    assert mode._plan.bench1 == {TARGET: -2, SECOND: 1}
    assert mode._plan.free == 0                   # 合成腾出一格，又被第二张占上


def test_ledger_counts_in_need_and_capacity_until_next_full_read(make_mode):
    from jccbrain.modes.autoroll import Ledger

    st = snapshot([SECOND], bench=occupied(8))
    mode, _ = make_mode([st], targets=[RollTarget(SECOND, 2)])
    mode._ledger = Ledger(free=-1)                # 记账：上一批买卡又占了一格 → 备战席满
    assert mode._buys(st, mode._need(st, mode.targets)) == []
    mode._ledger = Ledger(owned={SECOND: 3})
    assert mode._need(st, mode.targets) == {}


def test_card_still_unsure_after_full_read_does_not_trigger_again(make_mode):
    mode, _ = make_mode([snapshot()])
    mode.rolls = 1
    st = fast(snapshot([TARGET, "野区"]))
    st.shop[1].unsure = True
    assert mode._needs_full_read(st) == "有认不准的卡"
    mode._still_unsure.add("野区")              # 完整读取也认不准
    assert mode._needs_full_read(st) is None


@pytest.mark.parametrize("still_unsure", [False, True])
def test_unsure_card_rechecked_by_fast_trait_read_instead_of_full_read(make_mode, still_unsure):
    """快速读有认不准的卡：能读羁绊行的视觉只补一次带羁绊的快速读，不做完整读取。"""
    def frame(item):
        st = fast(snapshot(["野区", SECOND, SECOND, SECOND, SECOND], gold=2))
        st.shop[0].unsure, st.shop[0].item = not item, item
        return st

    mode, vision = make_mode([snapshot([SECOND] * 5, gold=4), frame(False)], max_rolls=1)
    vision.shop_traits_read = True
    traits_reads = []
    plain = vision.read_shop

    def read_shop(traits=False):
        if traits:
            traits_reads.append(1)
            return frame(not still_unsure)
        return plain()

    vision.read_shop = read_shop

    assert mode.loop() == "达到最大刷新次数 1"
    assert vision.read_count == 1 and len(traits_reads) == 1
    assert mode.full_reads == {"开局": 1, "认不准·补读羁绊": 1}
    assert ("野区" in mode._still_unsure) is still_unsure


def test_unsure_card_falls_back_to_full_read_without_trait_support(make_mode):
    st = fast(snapshot(["野区", SECOND, SECOND, SECOND, SECOND], gold=2))
    st.shop[0].unsure = True
    mode, vision = make_mode([snapshot([SECOND] * 5, gold=4), st], max_rolls=1)

    mode.loop()

    assert mode.full_reads["有认不准的卡"] == 1 and vision.read_count == 2


def test_fresh_unsure_name_needs_one_more_identical_frame(make_mode):
    """入场动画中途把卡名读错、连续两帧相同：再等一帧，名字变对了就不必补读。"""
    old = snapshot([SECOND] * 5)

    def garbled():
        st = fast(snapshot(["战不休", TARGET, TARGET, TARGET, TARGET]))
        st.shop[0].unsure = True
        return st

    good = fast(snapshot([TARGET] * 5))
    frames = iter([garbled(), garbled(), good, good])
    mode, vision = make_mode([old])
    vision.read_shop = lambda: next(frames)

    st = mode._wait_new_shop(old.shop_names)

    assert st.shop_names == [TARGET] * 5 and mode._wait_info["polls"] == 4


def test_stable_unsure_name_accepted_after_three_identical_frames(make_mode):
    old = snapshot([SECOND] * 5)

    def item():
        st = fast(snapshot(["野区", TARGET, TARGET, TARGET, TARGET]))
        st.shop[0].unsure = True
        return st

    frames = iter([item() for _ in range(10)])
    mode, vision = make_mode([old])
    vision.read_shop = lambda: next(frames)

    assert mode._wait_new_shop(old.shop_names).shop_names[0] == "野区"
    assert mode._wait_info["polls"] == 3
    mode._still_unsure.add("野区")                  # 已知认不准的卡不再多等
    frames = iter([item() for _ in range(10)])
    mode._wait_info = {}
    mode._wait_new_shop(old.shop_names)
    assert mode._wait_info["polls"] == 2


@pytest.mark.parametrize("changes", [False, True])
def test_trait_check_shares_third_frame_only_if_all_five_names_stay_stable(make_mode, changes):
    old = snapshot([SECOND] * 5)
    unsure = fast(snapshot(["陌生卡", TARGET, TARGET, TARGET, TARGET]))
    unsure.shop[0].unsure = True
    third = fast(snapshot([TARGET] * 5)) if changes else fast(snapshot(unsure.shop_names))
    third.shop[0].unsure = not changes
    frames = iter([unsure, unsure, third, third])
    mode, vision = make_mode([old])
    mode.rolls = 1
    vision.shop_traits_on_match = True
    requests = []

    def read_shop(*, traits_if_names=None):
        requests.append(traits_if_names)
        st = next(frames)
        st.raw["_ms"]["traits"] = st.shop_names == traits_if_names
        return st

    vision.read_shop = read_shop
    assert mode._wait_new_shop(old.shop_names) is third
    assert requests == [None, None, unsure.shop_names] + ([None] if changes else [])
    assert mode._still_unsure == (set() if changes else {"陌生卡"})
    assert mode._needs_full_read(third) is None


def test_checkpoint_confirms_shop_and_replaces_purchase_ledger(make_mode):
    old = snapshot([SECOND] * 5, gold=8)
    fast_shop = fast(snapshot([TARGET] * 5, gold=6))
    current = snapshot([TARGET] * 5, gold=6, bench=[(TARGET, 2)])
    current.raw["_ms"] = {"roll_checkpoint": True}
    mode, vision = make_mode([old])
    mode.rolls = FULL_READ_EVERY
    mode._ledger.owned[TARGET] = 1
    reads = []
    vision.read_shop = lambda: reads.append("strip") or fast_shop
    vision.read_roll_checkpoint = lambda: reads.append("window") or current

    assert mode._wait_new_shop(old.shop_names, 8) is current
    assert reads == ["strip", "window"]
    assert not mode._ledger and not mode._need(current, [RollTarget(TARGET, 2)])
    assert mode._last_inventory_roll == FULL_READ_EVERY and not mode._needs_full_read(current)


def test_cli_autoroll_can_publish_progress_and_finish(make_mode, capsys):
    from jccbrain.cli import _PrintSink

    mode, _ = make_mode([snapshot(bench=[(TARGET, 2)])])
    mode.sink = _PrintSink(False)
    assert "目标全部凑齐" in mode.loop()
    assert "D 牌目标" in capsys.readouterr().out


def test_changed_checkpoint_must_settle_and_be_checked_again(make_mode):
    old = snapshot([SECOND] * 5, gold=8)
    first = fast(snapshot([TARGET] * 5, gold=6))
    final = fast(snapshot([TARGET, SECOND, SECOND, SECOND, SECOND], gold=6))
    middle = snapshot([TARGET, None, SECOND, SECOND, SECOND], gold=6)
    middle.raw["_ms"] = {"roll_checkpoint": True}
    mode, vision = make_mode([old])
    mode.rolls = FULL_READ_EVERY
    strips = iter((first, final, final))
    vision.read_shop = lambda: next(strips)
    vision.read_roll_checkpoint = lambda: middle
    assert mode._wait_new_shop(old.shop_names, 8) is final
    assert mode._needs_full_read(final) == "定期核对"
    assert mode._last_inventory_roll == 0


def test_checkpoint_stops_on_new_phase_and_recent_inventory_restarts_interval(make_mode):
    old = snapshot([SECOND] * 5, gold=8)
    first = fast(snapshot([TARGET] * 5, gold=6))
    closed = GameState.from_dict({"phase": "augment", "shop": {"open": False}})
    mode, vision = make_mode([old])
    mode.rolls = FULL_READ_EVERY
    vision.read_shop = lambda: first
    vision.read_roll_checkpoint = lambda: closed
    assert mode._wait_new_shop(old.shop_names, 8) is closed and not closed.can_act

    mode._full_read("买卡未确认")
    mode.rolls += FULL_READ_EVERY - 1
    assert not mode._needs_full_read(first)
    mode.rolls += 1
    assert mode._needs_full_read(first) == "定期核对"
