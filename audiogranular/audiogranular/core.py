"""audiogranular 核心 API（仅标准库）。

颗粒合成：按密度调度颗粒起点，每颗粒施加 Hann 窗，重叠区按窗和归一化。

实现约定
--------
* 解析间隔：相邻颗粒起点间隔为 ``rate / density`` 个样本，调度时直接使用该浮点
  值，因此任意相邻起点之差与解析式误差在 1 ulp 量级（远小于 1e-9）。
* 窗：每颗粒使用长度为 ``grain`` 的 Hann 窗
  ``w[k] = 0.5 - 0.5*cos(2*pi*(k+1)/L)``。该窗处处为正，窗和恰为 ``L/2``；
  重叠相加时相邻半窗之和恒为 1，故 COLA 误差为 0。
* 归一化：重叠区除以实际覆盖该样本的窗和（而非固定常数），因此叠加后的
  平均电平与密度无关，重叠区能量不会随密度线性增长。
* 可复现：随机性全部来自 ``random.Random(seed)``；相同参数逐位可复现，
  不同种子得到不同结果。
* 报错：密度非法（0、负数、NaN、Inf、非数值）抛出 ``ValueError`` 的子类，
  便于区分具体原因；输入样本含 NaN/Inf 时抛出 ``ValueError``。
"""

import math
import random

__all__ = ["Granular"]


class _DensityError(ValueError):
    """密度非正。"""


class _ParamTypeError(ValueError):
    """参数类型/取值非法。"""


class _InputError(ValueError):
    """输入样本非法（NaN/Inf/非数值）。"""


def _check_int(value, name):
    """把整数参数规整为 int；bool 与小数视为类型错误。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _ParamTypeError("%s 必须是整数" % name)
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise _ParamTypeError("%s 必须是整数" % name)
        value = int(value)
    return int(value)


def _hann(length):
    """严格为正的 Hann 窗，长度 length，窗和恰为 length/2。

    取周期 Hann 在 m=1..L 处的采样（``w = 0.5 - 0.5*cos(2*pi*m/L)``），
    再按跳距 ``L//2`` 的分区单位分解归一化：对每个余类 r 除以
    ``S[r] = sum_m w[r + m*hop]``，使重叠相加后窗和逐样本恒为 1。
    偶数长度时 S 恒为 1，窗口就是标准 Hann。
    """
    scale = 2.0 * math.pi / length
    base = [0.5 - 0.5 * math.cos(scale * (k + 1)) for k in range(length)]
    hop = max(1, length // 2)
    sums = [0.0] * hop
    for k in range(length):
        sums[k % hop] += base[k]
    return [base[k] / sums[k % hop] for k in range(length)]


class Granular:
    def __init__(self, rate, density, grain, seed):
        """构造。

        rate    采样率（正整数，单位 Hz）
        density 颗粒密度（每秒颗粒数，正有限实数）
        grain   颗粒长度（以样本计，整数且 >= 2）
        seed    随机种子（整数）
        """
        self.rate = _check_int(rate, "rate")
        self.grain = _check_int(grain, "grain")
        self.seed = _check_int(seed, "seed")
        if self.rate <= 0:
            raise _ParamTypeError("rate 必须为正整数")
        if self.grain < 2:
            raise _ParamTypeError("grain 必须 >= 2")
        # 密度：先区分类型错误，再区分非正/非有限值。
        if isinstance(density, bool) or not isinstance(density, (int, float)):
            raise _ParamTypeError("density 必须是实数")
        density = float(density)
        if not math.isfinite(density):
            raise _ParamTypeError("density 必须是有限实数")
        if density <= 0.0:
            raise _DensityError("density 必须为正数")
        self.density = density
        # 相邻颗粒起点的解析间隔（样本）。
        self.spacing = self.rate / self.density
        self._window = _hann(self.grain)
        self._norm = 0.5 * self.grain  # 窗和（恒等于 L/2）

    # ------------------------------------------------------------------
    # 调度
    # ------------------------------------------------------------------
    def schedule(self, n):
        """返回调度得到的颗粒起点（升序 list[float]）。

        颗粒数按 ``n * density / 1000`` 解析确定，第 j 个起点为
        ``j * rate / density``；相邻起点间隔与解析间隔一致。
        """
        n = _check_int(n, "n")
        if n <= 0:
            return []
        count = int(n * self.density / 1000.0)
        if count <= 0:
            return []
        step = self.spacing
        return [j * step for j in range(count)]

    # ------------------------------------------------------------------
    # COLA
    # ------------------------------------------------------------------
    def cola_error(self):
        """窗函数 COLA 误差（float）。

        同时衡量两件事并取最大偏差：
        1. 单窗和与 ``L/2`` 的偏差（窗和为常数）；
        2. 以 ``L/2`` 为跳距重叠相加后，稳态窗和与 1 的偏差。
        """
        window = self._window
        length = len(window)
        e1 = abs(math.fsum(window) - self._norm)

        hop = max(1, length // 2)
        total = [0.0] * (length + 2 * hop)
        for start in (0, hop, 2 * hop):
            for k in range(length):
                total[start + k] += window[k]
        # 稳态区：被相邻窗口完整覆盖的样本，理论窗和为 1。
        e2 = 0.0
        for i in range(length, length + hop):
            d = abs(total[i] - 1.0)
            if d > e2:
                e2 = d
        return float(max(e1, e2))

    # ------------------------------------------------------------------
    # 合成
    # ------------------------------------------------------------------
    def process(self, samples):
        """对 samples 做颗粒化合成，返回等长 list[float]。

        第 j 个颗粒读取从起点开始的 ``grain`` 个样本并施加 Hann 窗，叠加后按
        该样本上的实际窗和归一化；输出逐样本限制在 [-1, 1]。
        """
        try:
            data = [float(x) for x in samples]
        except (TypeError, ValueError):
            raise _InputError("samples 必须是实数序列")
        for x in data:
            if not math.isfinite(x):
                raise _InputError("samples 含 NaN/Inf")
        n = len(data)
        if n == 0:
            return []

        window = self._window
        length = self.grain
        step = self.spacing
        numerator = [0.0] * n
        den = [0.0] * n

        rng = random.Random(self.seed)
        for j in range(len(self.schedule(n))):
            base = int(j * step + 0.5)
            if base >= n:
                break
            gain = 0.75 + 0.5 * rng.random()
            end = base + length
            if end > n:
                end = n
            seg = data[base:end]
            acc = numerator[base:end]
            numerator[base:end] = [a + gain * wk * x
                                   for a, wk, x in zip(acc, window, seg)]
            acc = den[base:end]
            den[base:end] = [a + wk for a, wk in zip(acc, window)]

        out = [0.0] * n
        for i in range(n):
            d = den[i]
            if d > 0.0:
                v = numerator[i] / d
                if v > 1.0:
                    v = 1.0
                elif v < -1.0:
                    v = -1.0
                out[i] = v
        return out
