"""ScreenCaptureKit 常驻视频流（只给自动 D 牌的快速读商店用），同进程运行。

历史：早年本机（旧 macOS + Swift 版 game-eye）SCStream 报 -3805 并卡死同进程后续截图，所以一直没用。
2026-11-04 在 macOS 26.5 上重测：
- 同进程先 CG 截图再起流、流运行中 CG 截图、停流后 CG 截图都正常；起流约 100 ms、约 60 帧/秒。
- 放到子进程反而不行：父进程截过图后（哪怕 2 秒前）子进程起流回调等不到，之后 CG 截图也会卡住超时
  （macOS 26 的 CGWindowListCreateImage 内部也走 ScreenCaptureKit）。
仍按“可能卡住”设计：起流/停流在专用线程上带超时，超时或出错就在本进程内永久停用视频流，退回 CG。
设置 autoroll.use_stream=false 可以整个关掉。

画面：按窗口点尺寸 × 屏幕缩放（Retina 为 2）取 BGRA 原始分辨率，取帧时再用 INTER_AREA 缩到点尺寸，
与 CGWindowListCreateImage(NominalResolution) + DeviceRGB 基本一致（实测平坦区域平均差 0.3，
差值 >4 的像素 0.6%、大多在字/图标边缘）。回调里只保留最新一帧的引用，取帧时才转换窗口下方那一条。
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from jccbrain.actuator.window import WindowInfo

log = logging.getLogger(__name__)

START_TIMEOUT = 2.0          # 取窗口列表 + 起流；实测约 100 ms
STOP_TIMEOUT = 1.0
FRESH_WAIT = 0.05            # 等“请求之后到达的新帧”最多这么久；等不到就用最新一帧
STALE_S = 0.5                # 最新一帧比这还旧：流停了（实测静止窗口也约 54 帧/秒），不能拿旧画面判断商店
CHECK_MEDIAN_DIFF = 2.0      # 起流后与 CG 横条比，中位差超过就不用视频流
COLOR_SPACE: str | None = "kCGColorSpaceSRGB"   # 与 CG 截图（画进 DeviceRGB）对齐；不设则用显示器色彩空间，外接屏上偏色、自检中位差约 4
CHECK_TRIES = 3              # 自检最多试几次（画面在动时单次比较可能对不上）

_disabled: str | None = None     # 起流/停流卡住过：本进程不再碰 SCStream
_output_class = None


class StreamUnavailable(RuntimeError):
    pass


def _output_type():
    """SCStreamOutput/Delegate 的 ObjC 类只能定义一次。"""
    global _output_class
    if _output_class is None:
        import CoreMedia
        import objc
        import ScreenCaptureKit as SC
        from Foundation import NSObject

        class JccStreamOutput(NSObject, protocols=[objc.protocolNamed("SCStreamOutput"),
                                                   objc.protocolNamed("SCStreamDelegate")]):
            def stream_didOutputSampleBuffer_ofType_(self, stream, sb, kind):
                if kind != SC.SCStreamOutputTypeScreen:
                    return
                atts = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sb, False)
                if not atts or atts[0].get(SC.SCStreamFrameInfoStatus) != SC.SCFrameStatusComplete:
                    return
                owner = getattr(self, "owner", None)
                if owner is not None:
                    owner._on_frame(sb)

            def stream_didStopWithError_(self, stream, error):
                owner = getattr(self, "owner", None)
                if owner is not None:
                    owner._on_error(str(error))

        _output_class = JccStreamOutput
    return _output_class


class StreamCapture:
    """视频流客户端。所有失败都抛 StreamUnavailable 或返回 False，调用方退回 CG。

    start_stream() 同步起流（约 100 ms）；stop_stream() 停流。临时缺少请求后的新帧可单次回退。
    起流/停流超时说明 ScreenCaptureKit 卡住了，整个进程停用视频流。
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._stream = None
        self._output = None
        self._sb = None
        self._t = 0.0
        self._error: str | None = None
        self._scale = 1
        self.ready = False
        self.failed: str | None = None
        self.window: tuple[int, int, int] | None = None   # (window_id, width, height)
        self.last_ms: dict = {}

    # ------------------------------------------------------------ 回调（ScreenCaptureKit 的队列线程）
    def _on_frame(self, sb) -> None:
        with self._cv:
            self._sb, self._t = sb, time.monotonic()
            self._cv.notify_all()

    def _on_error(self, error: str) -> None:
        with self._cv:
            self._error = error
            self._cv.notify_all()

    # ------------------------------------------------------------ 生命周期
    def start_stream(self, win: WindowInfo, check=None) -> bool:
        """同步起流；check(self) 为 False 时判定画面不可信，不启用。"""
        if _disabled or self.failed:
            self.failed = self.failed or _disabled
            return False
        w, h = round(win.width), round(win.height)
        try:
            self._call(lambda deadline: self._start(win, w, h, deadline), START_TIMEOUT, "起流")
            self.window = (win.window_id, w, h)
            self.ready = True
            if check is not None and not check(self):
                self._fail("视频流画面与截图不一致，不启用")
                return False
        except StreamUnavailable as exc:
            self._fail(str(exc))
            return False
        log.info("[STREAM] 视频流已就绪：窗口 %s %d×%d ×%d", win.window_id, w, h, self._scale)
        return True

    def stop_stream(self) -> None:
        self.ready = False
        stream, self._stream = self._stream, None
        with self._cv:
            self._sb = None
        if stream is None:
            return
        try:
            self._call(lambda deadline: self._stop(stream, deadline), STOP_TIMEOUT, "停流")
        except StreamUnavailable as exc:
            self._fail(str(exc))

    def _fail(self, reason: str) -> None:
        if self.failed is None:
            log.warning("[STREAM] 视频流不可用，改用 CG 截图：%s", reason)
        self.failed = reason
        if self._stream is not None:
            self.stop_stream()
        self.ready = False

    @staticmethod
    def _call(fn, timeout: float, what: str):
        """在专用线程跑 ScreenCaptureKit 调用；超时就把整个进程的视频流停用（不再碰可能卡住的服务）。"""
        global _disabled
        from jccbrain.vision.eye.capture import _STREAM_WORKER, CaptureError, CaptureTimeout

        if _disabled:
            raise StreamUnavailable(_disabled)
        try:
            return _STREAM_WORKER.call(lambda: fn(time.monotonic() + timeout), timeout + .2)
        except CaptureTimeout as exc:
            _disabled = f"{what}超时，本次运行不再使用视频流"
            raise StreamUnavailable(_disabled) from exc
        except CaptureError as exc:
            raise StreamUnavailable(f"{what}失败：{exc}") from exc

    def _start(self, win: WindowInfo, w: int, h: int, deadline: float) -> None:
        import CoreMedia
        import objc
        import Quartz
        import ScreenCaptureKit as SC
        from AppKit import NSApplication

        from jccbrain.vision.eye.capture import CaptureError, _await_sc

        NSApplication.sharedApplication()          # 没有 NSApplication 连不上录屏服务；GUI 里返回已有实例
        with objc.autorelease_pool():
            content = _await_sc(lambda callback:
                SC.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                    True, True, callback), deadline)
            window = next((x for x in content.windows() if x.windowID() == win.window_id), None)
            if window is None:
                raise CaptureError(f"ScreenCaptureKit 找不到窗口 {win.window_id}")
            filt = SC.SCContentFilter.alloc().initWithDesktopIndependentWindow_(window)
            scale = max(1, int(round(filt.pointPixelScale()))) if hasattr(filt, "pointPixelScale") else 2
            cfg = SC.SCStreamConfiguration.alloc().init()
            cfg.setWidth_(w * scale)
            cfg.setHeight_(h * scale)
            cfg.setShowsCursor_(False)
            cfg.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
            if COLOR_SPACE and hasattr(cfg, "setColorSpaceName_"):
                cfg.setColorSpaceName_(getattr(Quartz, COLOR_SPACE))
            cfg.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, 60))
            cfg.setQueueDepth_(4)
            cfg.setIgnoreShadowsSingleWindow_(True)
            cfg.setIgnoreGlobalClipSingleWindow_(True)
            output = _output_type().alloc().init()
            output.owner = self
            stream = SC.SCStream.alloc().initWithFilter_configuration_delegate_(filt, cfg, output)
            ok, err = stream.addStreamOutput_type_sampleHandlerQueue_error_(output, SC.SCStreamOutputTypeScreen, None, None)
            if not ok:
                raise CaptureError(f"addStreamOutput 失败：{err}")
            _await_sc(lambda callback: stream.startCaptureWithCompletionHandler_(
                lambda error: callback(True, error)), deadline)
        with self._cv:
            self._stream, self._output, self._scale = stream, output, scale
            self._sb, self._error, self._t = None, None, 0.0

    @staticmethod
    def _stop(stream, deadline: float) -> None:
        import objc

        from jccbrain.vision.eye.capture import _await_sc

        with objc.autorelease_pool():
            _await_sc(lambda callback: stream.stopCaptureWithCompletionHandler_(
                lambda error: callback(True, error)), deadline)

    # ------------------------------------------------------------ 取帧
    def grab_bottom(self, top: float, win: WindowInfo, *, fresh_only: bool = False) -> np.ndarray:
        """取一帧“这次请求之后到达的”画面（画面静止则取最新一帧），下方 [top, 1) 贴进整窗尺寸黑底图。"""
        if not self.ready:
            raise StreamUnavailable(self.failed or "视频流未就绪")
        w, h = round(win.width), round(win.height)
        if self.window != (win.window_id, w, h):
            self._fail("游戏窗口变了")
            raise StreamUnavailable("游戏窗口变了")
        t0 = time.perf_counter()
        after = time.monotonic()
        with self._cv:
            self._cv.wait_for(lambda: self._t > after or self._error, FRESH_WAIT)
            sb, t, error = self._sb, self._t, self._error
        stale = sb is not None and time.monotonic() - t > STALE_S
        if error or sb is None or stale:
            reason = (f"视频流中断：{error}" if error else "视频流还没有画面" if sb is None
                      else f"视频流超过 {STALE_S:g}s 没有新画面")
            self._fail(reason)
            raise StreamUnavailable(reason)
        if fresh_only and t <= after:
            raise StreamUnavailable("本次核对尚无新帧")
        try:
            part = self._convert(sb, w, h, int(np.floor(top * h)))
        except StreamUnavailable as exc:
            self._fail(str(exc))
            raise
        self.last_ms = {"stream": int((time.perf_counter() - t0) * 1000), "age": int((time.monotonic() - t) * 1000)}
        if part.shape[0] == h:
            return part
        y0 = h - part.shape[0]
        img = np.zeros((h, w, 3), np.uint8)
        img[y0:] = part
        return img

    def _convert(self, sb, w: int, h: int, y0: int) -> np.ndarray:
        import cv2
        import CoreMedia
        import Quartz

        scale = self._scale
        pb = CoreMedia.CMSampleBufferGetImageBuffer(sb)
        if pb is None:
            raise StreamUnavailable("视频流帧没有图像")
        Quartz.CVPixelBufferLockBaseAddress(pb, Quartz.kCVPixelBufferLock_ReadOnly)
        try:
            ph, pw = Quartz.CVPixelBufferGetHeight(pb), Quartz.CVPixelBufferGetWidth(pb)
            if (pw, ph) != (w * scale, h * scale):
                raise StreamUnavailable(f"帧尺寸 {pw}×{ph} 与窗口 {w}×{h}×{scale} 不符")
            bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
            raw = Quartz.CVPixelBufferGetBaseAddress(pb).as_buffer(bpr * ph)
            rows = np.frombuffer(raw, np.uint8).reshape(ph, bpr // 4, 4)[y0 * scale:, :pw, :3]
            if scale == 1:
                return rows.copy()
            return cv2.resize(rows, (w, h - y0), interpolation=cv2.INTER_AREA)
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(pb, Quartz.kCVPixelBufferLock_ReadOnly)


def strip_diff(stream_img: np.ndarray, cg_img: np.ndarray, top: float) -> float:
    """视频流横条与 CG 横条的中位差；尺寸不同视为无穷大。"""
    if stream_img.shape != cg_img.shape:
        return float("inf")
    y0 = int(np.floor(top * cg_img.shape[0]))
    diff = np.abs(stream_img[y0:].astype(np.int16) - cg_img[y0:].astype(np.int16))
    return float(np.median(diff))


def strip_matches(stream_img: np.ndarray, cg_img: np.ndarray, top: float) -> bool:
    """起流自检：同一时刻附近的视频流横条与 CG 横条中位差不超过 CHECK_MEDIAN_DIFF。"""
    return strip_diff(stream_img, cg_img, top) <= CHECK_MEDIAN_DIFF


def full_matches(stream_img: np.ndarray, cg_img: np.ndarray) -> bool:
    """核对上、中、下三个区域；棋盘与商店须同时通过视频流自检。"""
    if stream_img.shape != cg_img.shape or stream_img.shape[0] < 3:
        return False
    bands = zip(np.array_split(stream_img, 3), np.array_split(cg_img, 3))
    return all(strip_matches(a[::8, ::8], b[::8, ::8], 0.) for a, b in bands)
