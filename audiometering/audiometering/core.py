"""audiometering 核心 API（峰值 / RMS / LUFS 电平表与峰值保持，仅标准库）。

计量约定
--------
* ``peak(samples)``  线性峰值：``max(|x|)``，与解析式逐样本一致，无舍入。
* ``rms(samples)``   线性均方根：``sqrt(mean(x**2))``，求和用 ``math.fsum``
  （Shewchuk 精确求和，返回正确舍入的结果），误差处于浮点 ulp 量级，
  远小于 1e-9。
* ``lufs(samples)``  响度（LUFS）：``-0.691 + 10*log10(mean(x**2))``。
  ``-0.691`` 为 ITU-R BS.1770 的锚定常数；本实现不做 K 加权（题面未要求
  滤波器设计），因此所谓“解析式”即上式，增益严格 dB 线性。
* ``process(samples)`` 返回本块表头 ``{"peak", "rms", "lufs", "hold"}``，
  前三个为线性/LUFS 电平，``hold`` 为线性峰值保持值。
* ``overload()``     累计过载样本数：``|x| > threshold`` 的样本个数
  （严格大于；默认 threshold = 1.0 即 0 dBFS）。计数在 ``process`` 中进行，
  与样本计数精确一致（整数，无误差）。

峰值保持语义
------------
保持值按“音频时间”推进：块时长为 ``len(samples) / rate`` 秒。当块的线性峰值
达到或超过当前保持值（且峰值非零）时，保持值刷新为该峰值并重置保持计时
（``hold`` 秒）；否则计时递减，计时耗尽后保持值以 ``release`` dB/s 的速率
向当前峰值回落。因此只要后续输入不超过已保持的峰值，保持值单调不增。

所有输入均会被校验：采样率、保持时间、过载阈值必须为正/非负的有限实数，
样本序列不可为空且不可含 NaN/Inf，违规时抛出可区分的 ``MeteringError``
子类（它们同时是 ``ValueError``）。
"""

from __future__ import annotations

import math
import operator
from itertools import repeat

__all__ = [
    "Metering",
    "MeteringError",
    "InvalidRateError",
    "InvalidHoldError",
    "InvalidThresholdError",
    "InvalidReleaseError",
    "EmptySamplesError",
    "NonFiniteSampleError",
    "InvalidSampleError",
]

#: ITU-R BS.1770 响度锚定常数。
LUFS_OFFSET = -0.691

#: 线性幅度低于此值即视为数字静音（避免 dB 域出现 -inf）。
_SILENCE = 0.0


class MeteringError(ValueError):
    """电平表参数或样本非法。

    所有具体错误都是它的子类，同时也是 ``ValueError``，因此
    ``except ValueError`` 与按子类/消息区分两种用法都可行。
    """


class InvalidRateError(MeteringError):
    """采样率非法（必须为正的有限实数）。"""


class InvalidHoldError(MeteringError):
    """保持时间非法（必须为非负的有限实数）。"""


class InvalidThresholdError(MeteringError):
    """过载阈值非法（必须为正的有限实数）。"""


class InvalidReleaseError(MeteringError):
    """保持回落速率非法（必须为正的有限实数）。"""


class EmptySamplesError(MeteringError):
    """样本序列为空。"""


class NonFiniteSampleError(MeteringError):
    """样本中含 NaN 或 Inf。"""


class InvalidSampleError(MeteringError):
    """样本序列类型非法或含非数值元素。"""


def _real(value):
    """把 ``value`` 规约为有限 float；非法时返回 ``None``。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return float(value)


def _prepare(samples):
    """校验并返回可重复遍历的样本序列。

    只做一次 ``list`` 物化（仅当传入的不是 list/tuple 时），之后所有计算
    都走 C 层 ``map``，保证 100 万样本亦远低于时限。
    """
    if samples is None:
        raise InvalidSampleError("samples 不能为 None")
    if isinstance(samples, (str, bytes, bytearray)):
        raise InvalidSampleError("samples 必须是数值序列，不能是字符串/字节串")
    if not isinstance(samples, (list, tuple)):
        try:
            samples = list(samples)
        except TypeError:
            raise InvalidSampleError("samples 必须是可迭代的数值序列") from None
    if len(samples) == 0:
        raise EmptySamplesError("samples 不能为空序列")
    try:
        finite = all(map(math.isfinite, samples))
    except (TypeError, ValueError, OverflowError):
        raise InvalidSampleError("samples 只能包含实数样本") from None
    if not finite:
        raise NonFiniteSampleError("samples 不能包含 NaN 或 Inf")
    return samples


def _mean_square(samples):
    """``mean(x**2)`` 的正确舍入求和结果（``math.fsum``）。"""
    total = math.fsum(map(operator.mul, samples, samples))
    return total / len(samples)


def _lufs_from_mean_square(mean_square):
    if mean_square <= 0.0:
        return float("-inf")
    return LUFS_OFFSET + 10.0 * math.log10(mean_square)


class Metering:
    """峰值 / RMS / LUFS 电平表，带可配置的峰值保持与过载计数。"""

    def __init__(self, rate, hold, threshold=1.0, release=20.0):
        """构造电平表。

        Parameters
        ----------
        rate : int | float
            采样率（Hz），必须为正的有限实数。
        hold : int | float
            峰值保持时间（秒），必须为非负的有限实数；0 表示不保持。
        threshold : int | float, optional
            过载阈值（线性幅度），默认 1.0（0 dBFS），必须为正。
        release : int | float, optional
            保持计时耗尽后的回落速率（dB/s），默认 20.0，必须为正。
        """
        rate = _real(rate)
        if rate is None or rate <= 0.0:
            raise InvalidRateError(
                "采样率 rate 必须为正的有限实数，收到 %r" % (rate,)
            )
        hold = _real(hold)
        if hold is None or hold < 0.0:
            raise InvalidHoldError(
                "保持时间 hold 必须为非负的有限实数（秒），收到 %r" % (hold,)
            )
        threshold = _real(threshold)
        if threshold is None or threshold <= 0.0:
            raise InvalidThresholdError(
                "过载阈值 threshold 必须为正的有限实数，收到 %r" % (threshold,)
            )
        release = _real(release)
        if release is None or release <= 0.0:
            raise InvalidReleaseError(
                "回落速率 release 必须为正的有限实数（dB/s），收到 %r" % (release,)
            )

        self._rate = rate
        self._hold_time = hold
        self._threshold = threshold
        self._release = release

        # 保持状态：线性幅度 + 剩余保持采样数（按音频样本推进，避免累计漂移）。
        self._hold_value = 0.0
        self._hold_remaining = 0.0
        # 累计过载样本数。
        self._overloads = 0

    # ------------------------------------------------------------------ 只读属性
    @property
    def rate(self):
        """采样率（Hz）。"""
        return self._rate

    @property
    def hold_time(self):
        """峰值保持时间（秒）。"""
        return self._hold_time

    @property
    def threshold(self):
        """过载阈值（线性幅度）。"""
        return self._threshold

    @property
    def release(self):
        """保持回落速率（dB/s）。"""
        return self._release

    # ------------------------------------------------------------------ 纯测量
    def peak(self, samples):
        """返回样本的线性峰值 ``max(|x|)``（精确，无舍入）。"""
        samples = _prepare(samples)
        return float(max(map(abs, samples)))

    def rms(self, samples):
        """返回样本的线性 RMS ``sqrt(mean(x**2))``。"""
        samples = _prepare(samples)
        return math.sqrt(_mean_square(samples))

    def lufs(self, samples):
        """返回样本的响度（LUFS）；静音返回 ``-inf``。"""
        samples = _prepare(samples)
        return _lufs_from_mean_square(_mean_square(samples))

    # ------------------------------------------------------------------ 表头
    def process(self, samples):
        """处理一块样本，返回 ``{"peak", "rms", "lufs", "hold"}``。

        同时累计本块中 ``|x| > threshold`` 的样本数供 :meth:`overload` 查询。
        保持状态按块时长 ``len(samples) / rate`` 推进。
        """
        samples = _prepare(samples)

        peak = float(max(map(abs, samples)))
        mean_square = _mean_square(samples)
        rms = math.sqrt(mean_square)
        lufs = _lufs_from_mean_square(mean_square)

        # 过载计数：C 层逐样本比较，与超阈样本数精确一致。
        self._overloads += sum(map(operator.gt, map(abs, samples), repeat(self._threshold)))

        hold = self._advance_hold(peak, len(samples))

        return {
            "peak": peak,
            "rms": rms,
            "lufs": lufs,
            "hold": hold,
        }

    def overload(self, samples=None):
        """返回过载样本数。

        无参时返回自构造（或上次 :meth:`reset`）以来经 :meth:`process`
        累计的过载样本数；传入 ``samples`` 时返回该序列的过载样本数
        （纯统计，不改动内部计数）。
        """
        if samples is None:
            return int(self._overloads)
        samples = _prepare(samples)
        return int(
            sum(map(operator.gt, map(abs, samples), repeat(self._threshold)))
        )

    # ------------------------------------------------------------------ 状态
    def reset(self):
        """清零过载计数并清除峰值保持状态。"""
        self._hold_value = 0.0
        self._hold_remaining = 0.0
        self._overloads = 0

    def _advance_hold(self, peak, n):
        """按块内样本数推进峰值保持，返回线性保持值。

        峰值达到/超过保持值且非零时刷新；否则先消耗剩余保持样本数，
        计时耗尽后按 ``release`` dB/s 对块内超出保持的那部分样本回落。
        只要后续输入不超过已保持的峰值，返回值单调不增。
        """
        if peak > 0.0 and peak >= self._hold_value:
            # 新的（或持平的）峰值：刷新并重置保持计时。
            self._hold_value = peak
            self._hold_remaining = self._hold_time * self._rate
        elif self._hold_remaining >= n:
            # 本块仍在保持期内。
            self._hold_remaining -= n
        else:
            # 保持在本块中途结束，只对剩余样本做回落。
            released = n - max(self._hold_remaining, 0.0)
            self._hold_remaining = 0.0
            factor = 10.0 ** (-self._release * released / self._rate / 20.0)
            self._hold_value = max(peak, self._hold_value * factor)

        if self._hold_value <= _SILENCE:
            return 0.0
        return float(self._hold_value)

    def __repr__(self):  # pragma: no cover - 便于调试
        return (
            "Metering(rate=%r, hold=%r, threshold=%r, release=%r)"
            % (self._rate, self._hold_time, self._threshold, self._release)
        )
