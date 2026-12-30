"""视频流客户端的控制逻辑：用替身代替 ScreenCaptureKit 起停流、像素转换和帧回调。"""
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from jccbrain.actuator.window import WindowInfo
from jccbrain.core.models import GameState
from jccbrain.vision.eye import stream as S

WIN = WindowInfo("金铲铲之战", "", 1, 0., 0., 20., 10., 7)


@pytest.fixture(autouse=True)
def fresh_process_state(monkeypatch):
    monkeypatch.setattr(S, "_disabled", None)
    monkeypatch.setattr(S, "FRESH_WAIT", .05)


def fake_capture(monkeypatch, *, start=None):
    capture = S.StreamCapture()
    calls = {"start": 0, "stop": 0}

    def fake_start(win, w, h, deadline):
        calls["start"] += 1
        if start is not None:
            start()

    def fake_stop(stream, deadline):
        calls["stop"] += 1

    monkeypatch.setattr(capture, "_start", fake_start)
    monkeypatch.setattr(capture, "_stop", fake_stop)
    monkeypatch.setattr(capture, "_convert", lambda sb, w, h, y0: np.full((h - y0, w, 3), sb, np.uint8))
    return capture, calls


def started(monkeypatch, **kw):
    capture, calls = fake_capture(monkeypatch, **kw)
    assert capture.start_stream(WIN)
    capture._stream = object()          # 替身 _start 不建真流；停流时要有东西可停
    return capture, calls


def test_grab_waits_for_frame_after_request_and_pastes_strip(monkeypatch):
    capture, _ = started(monkeypatch)
    capture._on_frame(1)                 # 请求之前的旧帧
    threading.Timer(.01, capture._on_frame, args=(5,)).start()

    img = capture.grab_bottom(.7, WIN)

    assert img.shape == (10, 20, 3)
    assert not img[:7].any() and (img[7:] == 5).all()
    assert set(capture.last_ms) == {"stream", "age"}


def test_static_screen_uses_latest_frame_after_short_wait(monkeypatch):
    capture, _ = started(monkeypatch)
    capture._on_frame(3)
    started_at = time.monotonic()

    img = capture.grab_bottom(.7, WIN)

    assert (img[7:] == 3).all()
    assert time.monotonic() - started_at >= S.FRESH_WAIT * .9


@pytest.mark.parametrize("problem", ["no_frame", "error", "stale"])
def test_missing_frames_or_stream_error_disable_this_run(monkeypatch, problem):
    capture, calls = started(monkeypatch)
    if problem == "error":
        capture._on_frame(1)
        capture._on_error("被系统停止")
    if problem == "stale":
        capture._on_frame(1)
        capture._t -= S.STALE_S + .1
    with pytest.raises(S.StreamUnavailable):
        capture.grab_bottom(.7, WIN)
    assert not capture.ready and capture.failed and calls["stop"] == 1
    assert not capture.start_stream(WIN)          # 本轮不再重试


def test_window_change_disables_stream(monkeypatch):
    capture, _ = started(monkeypatch)
    capture._on_frame(1)
    with pytest.raises(S.StreamUnavailable):
        capture.grab_bottom(.7, WindowInfo("金铲铲之战", "", 1, 0., 0., 40., 20., 7))
    assert capture.failed == "游戏窗口变了"


def test_failed_self_check_never_becomes_ready(monkeypatch):
    capture, _ = fake_capture(monkeypatch)
    assert not capture.start_stream(WIN, check=lambda c: False)
    assert not capture.ready and "不一致" in capture.failed


def test_start_timeout_disables_stream_for_whole_process(monkeypatch):
    monkeypatch.setattr(S, "START_TIMEOUT", .05)
    capture, _ = fake_capture(monkeypatch, start=lambda: time.sleep(.5))
    assert not capture.start_stream(WIN)
    assert S._disabled and "超时" in capture.failed
    other, calls = fake_capture(monkeypatch)
    assert not other.start_stream(WIN) and calls["start"] == 0
    time.sleep(.5)                       # 等替身线程退出，避免影响后面的用例


def test_strip_self_check_uses_median_of_strip_only():
    cg = np.zeros((10, 20, 3), np.uint8)
    stream = cg.copy()
    stream[:7] = 200                 # 横条以上本来就是黑的，不参与比较
    stream[7:, :2] = 255             # 少量边缘差异不影响中位数
    assert S.strip_matches(stream, cg, .7)
    stream[7:] = 9
    assert not S.strip_matches(stream, cg, .7)


# ---------------------------------------------------------------------------- 接入 PyEyeProvider
def provider_with(stream):
    from jccbrain.vision.pyeye import PyEyeProvider

    provider = PyEyeProvider()
    provider.start = lambda: None
    provider._last = GameState.from_dict({"phase": "planning", "gold": 30})
    provider._capture = SimpleNamespace(grab_bottom=Mock(return_value=(np.zeros((10, 20, 3), np.uint8), WIN)),
                                        locator=SimpleNamespace(find=lambda *a: WIN), backend="cg")
    provider._reader = SimpleNamespace(read_shop=Mock(return_value={"phase": "planning"}),
                                       last_ocr_cells=0, last_glyph_hits=0)
    provider._stream, provider._stream_wanted = stream, stream is not None
    return provider


def test_read_shop_prefers_ready_stream():
    stream = SimpleNamespace(ready=True, failed=None, grab_bottom=Mock(return_value=np.ones((10, 20, 3), np.uint8)))
    provider = provider_with(stream)

    st = provider.read_shop()

    provider._capture.grab_bottom.assert_not_called()
    assert st.raw["_ms"]["source"] == "stream"
    assert provider._reader.read_shop.call_args.args[0].all()


def test_read_shop_starts_stream_with_cg_self_check_then_uses_it():
    def start_stream(win, check):
        stream.ready = True
        return check(stream)

    stream = SimpleNamespace(ready=False, failed=None, start_stream=Mock(side_effect=start_stream),
                             grab_bottom=Mock(return_value=np.zeros((10, 20, 3), np.uint8)))
    provider = provider_with(stream)

    assert provider.read_shop().raw["_ms"]["source"] == "stream"
    stream.start_stream.assert_called_once()
    assert provider._capture.grab_bottom.call_count == 2        # 只有自检前后各一次 CG


@pytest.mark.parametrize("frames,ok,checks", [
    ([9, 0, 0], True, 2),       # 第一次画面在动对不上，第二次对上，之后正常取帧
    ([9, 9, 9], False, 3)])     # 连试 3 次都对不上：不启用
def test_self_check_retries_while_screen_moves(frames, ok, checks):
    seq = iter(frames)

    def start_stream(win, check):
        stream.ready = check(stream)
        return stream.ready

    stream = SimpleNamespace(ready=False, failed=None, start_stream=Mock(side_effect=start_stream),
                             grab_bottom=Mock(side_effect=lambda *a: np.full((10, 20, 3), next(seq), np.uint8)))
    provider = provider_with(stream)

    img = provider._stream_image(.7)

    assert (img is not None) is ok
    assert provider._capture.grab_bottom.call_count == 2 * checks
    assert stream.grab_bottom.call_count == checks + ok


@pytest.mark.parametrize("ready,failed,error", [
    (False, "起流超时", None), (True, None, S.StreamUnavailable("中断"))])
def test_read_shop_falls_back_to_cg_strip(ready, failed, error):
    stream = SimpleNamespace(ready=ready, failed=failed, grab_bottom=Mock(side_effect=error))
    provider = provider_with(stream)

    st = provider.read_shop()

    provider._capture.grab_bottom.assert_called_once()
    assert st.raw["_ms"]["source"] == "cg"


def test_streaming_context_creates_and_always_stops(monkeypatch):
    from jccbrain.vision.pyeye import PyEyeProvider

    instances = []

    class FakeStream:
        def __init__(self):
            self.stopped = False
            instances.append(self)

        def stop_stream(self):
            self.stopped = True

    monkeypatch.setattr(S, "StreamCapture", FakeStream)
    provider = PyEyeProvider()
    provider.start = lambda: None
    provider._capture = SimpleNamespace(locator=SimpleNamespace(find=lambda *a: WIN), backend="cg")
    with pytest.raises(RuntimeError):
        with provider.streaming():
            assert provider._stream is instances[0] and provider._stream_wanted
            raise RuntimeError("D 牌异常")
    assert instances[0].stopped and provider._stream is None and not provider._stream_wanted

    provider._capture.backend = "sc"                    # CG 已不可用时不开视频流
    with provider.streaming():
        assert provider._stream is None
    assert len(instances) == 1


def test_checkpoint_requires_a_frame_delivered_after_request(monkeypatch):
    capture, _ = started(monkeypatch)
    capture._on_frame(3)
    with pytest.raises(S.StreamUnavailable, match="尚无新帧"):
        capture.grab_bottom(0., WIN, fresh_only=True)
    assert capture.ready
    threading.Timer(.01, capture._on_frame, args=(5,)).start()
    assert (capture.grab_bottom(0., WIN, fresh_only=True) == 5).all()


@pytest.mark.parametrize("upper_matches", [True, False])
def test_stream_is_checked_before_first_click_and_upper_mismatch_only_disables_full_frames(upper_matches):
    cg = np.zeros((90, 120, 3), np.uint8)
    frame = cg.copy()
    if not upper_matches:
        frame[:50] = 90

    def start(win, check):
        stream.ready = check(stream)
        return stream.ready

    stream = SimpleNamespace(ready=False, failed=None, start_stream=start, grab_bottom=Mock(return_value=frame))
    provider = provider_with(stream)
    provider.interval_override_s = 0
    before = cg.copy()
    provider._capture.grab = Mock(side_effect=[(before, WIN), (cg, WIN)], return_value=(cg, WIN))
    provider._capture.grab_bottom = Mock(return_value=(cg, WIN))
    provider._reader.read = Mock(side_effect=lambda *a, **kw: {"phase": "planning", "shop": {"open": True}})
    provider._observe_augment_diagnostics = Mock()

    provider.read()
    assert stream.ready and provider._stream_full_ok is upper_matches
    assert stream.grab_bottom.call_count == 1  # 开局自检完成，首个点击后无须起流
    assert provider._reader.read.call_args.args[0] is cg  # 开局决策取自自检结束时的新截图
    provider._capture.grab.side_effect = None
    provider._capture.grab.reset_mock()
    st = provider.read_roll_checkpoint()
    assert st.raw["_ms"]["source"] == ("stream" if upper_matches else "cg")
    if upper_matches:
        stream.grab_bottom.assert_called_with(0., WIN, fresh_only=True)
        provider._capture.grab.assert_not_called()
    else:
        provider._capture.grab.assert_called_once()
    assert provider.read_shop().raw["_ms"]["source"] == "stream"


def test_delayed_stream_checkpoint_uses_current_cg_and_next_full_read_is_complete():
    stream = SimpleNamespace(ready=True, failed=None, grab_bottom=Mock(side_effect=S.StreamUnavailable("旧帧")))
    provider = provider_with(stream)
    provider._stream_full_ok = True
    provider._capture.grab = Mock(return_value=(object(), WIN))
    provider._reader.read = Mock(side_effect=lambda *a, **kw: {"phase": "planning", "shop": {"open": True}})
    provider._observe_augment_diagnostics = Mock()
    provider.interval_override_s = 0
    assert provider.read_roll_checkpoint().raw["_ms"]["source"] == "cg"
    provider._reader.read.assert_called_once_with(provider._capture.grab.return_value[0], roll_checkpoint=True)
    assert "roll_checkpoint" not in provider.read(fresh=False).raw["_ms"]
    assert provider._capture.grab.call_count == 2
