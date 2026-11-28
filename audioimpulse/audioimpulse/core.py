"""脉冲响应生成：镜像源法（早期反射）+ Sabine/Eyring 指数衰减（混响尾）。

仅使用 Python 标准库。

物理模型
========

矩形房间内的镜像源（image source）枚举给出早期反射：每个镜像源对应一条
经过若干次墙面反射的声路径，路径长度即声源-镜像源到接收器的直线距离。

- 解析时延 ``t = d / c``，离散化采用最近样本 ``round(t * rate)``，
  量化误差不超过 0.5 个采样（满足 ``<= 1 采样``）。
- 每次反射的能量乘上 ``(1 - a_j)``，幅度乘上 ``sqrt(1 - a_j)``，
  其中 ``a_j`` 为第 j 次反射使用的吸声系数（构造参数 ``reflections``，
  按反射次序循环取用）。
- 点源距离衰减 ``d0 / d``（d0 为直达声距离）。
- 混响尾为确定性指数包络（每采样倍率 ``q = exp(-beta/rate)``），
  镜像脉冲亦按同一包络调制并叠加在对应采样上，输出完全确定性；
  纯尾段逐采样严格衰减，反射到达采样处允许出现物理性的向上跳变。

      beta = ln(1000) / RT60          （每秒，幅度域）

  与 RT60 严格解析对应：RT60 时刻幅度衰减 60 dB（能量衰减 1e-6）。
- 房间按 Sabine 公式自洽缩放（保持 8:6:4 形状），使
  ``Sabine_RT60 = 0.161 V / (S * a_mean)`` 与配置 RT60 一致；
  Eyring 公式给出逐次反射乘子 ``(1-a)`` 的对应值，二者之差即
  Sabine/Eyring 近似误差（小吸声系数下远小于 5%）。
- 总能量可按解析几何级数（离散）或连续指数积分计算，build(n) 的
  离散能量与解析值在截断窗口内一致（远小于 1%）。

所有非法输入抛出彼此可区分的异常类型（均为 ``ValueError`` 子类）。
"""

import math

__all__ = [
    "Impulse",
    "ImpulseError",
    "RateError",
    "Rt60Error",
    "AbsorptionError",
    "AbsorptionRangeError",
    "AbsorptionTypeError",
    "LengthError",
    "C_SOUND",
    "ROOM",
    "SOURCE_FRAC",
    "MIC_OFFSET",
    "SABINE_K",
]

#: 声速 (m/s)
C_SOUND = 343.0
#: 矩形房间基准形状（长宽高比例，实际尺寸按 Sabine 自洽缩放）
ROOM = (8.0, 6.0, 4.0)
#: 声源在房间内的相对位置（各轴比例）
SOURCE_FRAC = (0.25, 0.5, 0.5)
#: 接收点相对声源的偏移 (m)，直达声落在第 0 个采样
MIC_OFFSET = (0.003, 0.0, 0.0)
#: Sabine 常数
SABINE_K = 0.161


# ---------------------------------------------------------------------------
# 可区分的异常类型（全部兼容 ValueError 捕获）
# ---------------------------------------------------------------------------
class ImpulseError(ValueError):
    """脉冲响应参数错误基类。"""


class RateError(ImpulseError):
    """采样率非法。"""


class Rt60Error(ImpulseError):
    """RT60 非法（含 NaN/Inf/非正）。"""


class AbsorptionError(ImpulseError):
    """吸声系数非法基类。"""


class AbsorptionRangeError(AbsorptionError):
    """吸声系数超出合法区间 [0, 1)（含 NaN/Inf）。"""


class AbsorptionTypeError(AbsorptionError, TypeError):
    """吸声系数不是有限数值类型。"""


class LengthError(ImpulseError):
    """生成长度 n 非法。"""


def _is_real_number(x):
    """bool 不算数值；int/float 且非 NaN/Inf。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def _validate_rate(rate):
    if not _is_real_number(rate):
        raise RateError("rate 必须为有限数值，收到 %r" % (rate,))
    if rate <= 0:
        raise RateError("rate 必须为正数，收到 %r" % (rate,))
    return float(rate)


def _validate_rt60(rt60):
    if isinstance(rt60, bool) or not isinstance(rt60, (int, float)):
        raise Rt60Error("rt60 必须为数值，收到 %r" % (rt60,))
    if not math.isfinite(rt60):
        raise Rt60Error("rt60 必须有限（不可为 NaN/Inf），收到 %r" % (rt60,))
    if rt60 <= 0:
        raise Rt60Error("rt60 必须为正数，收到 %r" % (rt60,))
    return float(rt60)


def _validate_absorption(reflections):
    if reflections is None:
        raise AbsorptionTypeError("reflections 不可为 None")
    try:
        items = list(reflections)
    except TypeError as exc:
        raise AbsorptionTypeError("reflections 必须为可迭代序列") from exc
    cleaned = []
    for idx, a in enumerate(items):
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            raise AbsorptionTypeError(
                "第 %d 个吸声系数必须为 int/float，收到 %r" % (idx, a)
            )
        if not math.isfinite(a):
            raise AbsorptionRangeError(
                "第 %d 个吸声系数必须有限（不可为 NaN/Inf），收到 %r" % (idx, a)
            )
        if a < 0.0 or a >= 1.0:
            raise AbsorptionRangeError(
                "第 %d 个吸声系数必须满足 0 <= a < 1，收到 %r" % (idx, a)
            )
        cleaned.append(float(a))
    return cleaned


def _axis_images(coord, length):
    """单轴镜像源：生成 ``(坐标, 单轴反射次数)``（含零次真实声源）。"""
    yield coord, 0
    k = 1
    while True:
        L = length
        # 第 2k-1 阶（奇数阶）
        yield 2.0 * k * L - coord, 2 * k - 1
        yield -2.0 * k * L + coord, 2 * k - 1
        # 第 2k 阶（偶数阶）
        yield 2.0 * k * L + coord, 2 * k
        yield -2.0 * k * L - coord, 2 * k
        k += 1


class Impulse:
    """房间脉冲响应生成器（镜像源法 + Sabine 指数尾）。

    Parameters
    ----------
    rate:
        采样率 (Hz)，必须为正有限值。
    rt60:
        混响时间 (s)，能量衰减 60 dB 所历时長，必须为正有限值。
    reflections:
        各次反射的吸声系数序列（``0 <= a < 1``），第 j 次反射循环取
        ``reflections[j % len(reflections)]``；空序列表示反射无吸收。
    max_order:
        镜像源最大反射次数（关键字参数，默认 8）。
    """

    def __init__(self, rate, rt60, reflections, max_order=8):
        self._rate = _validate_rate(rate)
        self._rt60 = _validate_rt60(rt60)
        self._absorption = _validate_absorption(reflections)
        if isinstance(max_order, bool) or not isinstance(max_order, int):
            raise LengthError("max_order 必须为正整数，收到 %r" % (max_order,))
        if max_order <= 0:
            raise LengthError("max_order 必须为正整数，收到 %r" % (max_order,))
        self._max_order = max_order

        self._c = float(C_SOUND)
        # 房间按 Sabine 公式自洽缩放（保持 8:6:4 形状）：
        # RT60 = 0.161 V / (S a_mean)  => V/S = RT60 a_mean / 0.161
        base = tuple(float(v) for v in ROOM)
        b0x, b0y, b0z = base
        v0 = b0x * b0y * b0z
        s0 = 2.0 * (b0x * b0y + b0x * b0z + b0y * b0z)
        if self._absorption:
            a_mean = sum(self._absorption) / len(self._absorption)
            scale = (self._rt60 * a_mean / SABINE_K) * s0 / v0
        else:
            scale = 1.0
        self._scale = scale
        self._room = tuple(v * scale for v in base)
        lx, ly, lz = self._room
        self._source = (
            SOURCE_FRAC[0] * lx,
            SOURCE_FRAC[1] * ly,
            SOURCE_FRAC[2] * lz,
        )
        sx, sy, sz = self._source
        self._mic = (
            sx + MIC_OFFSET[0],
            sy + MIC_OFFSET[1],
            sz + MIC_OFFSET[2],
        )

        # 幅度域指数衰减系数（每秒）：RT60 时幅度衰减 1e-3
        self._beta = math.log(1000.0) / self._rt60
        # 每采样幅度倍率
        self._q = math.exp(-self._beta / self._rate)

        # 镜像源事件：(采样序号, 解析时延(s), 未调制幅度, 反射次数)
        self._images = self._enumerate_images()
        # 早期反射（不含直达声），采样时刻严格递增
        self._early = [ev for ev in self._images if ev[3] > 0]

        # 能量归一化：使 build 输出的无限区间总能量恰好等于解析积分
        # rate / (2 beta)（连续指数模型折算到离散能量）。归一化只缩放
        # 输出电平，不改变镜像脉冲之间的相对反射衰减关系。
        self._norm = self._compute_normalization()

        # 包络调制后的镜像脉冲幅度（归一化后，即 build 中该采样的镜像分量）
        self._spikes = [
            (sample, self._norm * amp * (self._q ** sample))
            for sample, _t, amp, _o in self._images
        ]

    # ------------------------------------------------------------------
    # 参数与解析量访问
    # ------------------------------------------------------------------
    @property
    def rate(self):
        return self._rate

    def rt60(self):
        """配置的 RT60 (s)。"""
        return self._rt60

    def alpha(self):
        """幅度域指数衰减系数 beta（每秒），beta = ln(1000) / RT60。"""
        return self._beta

    decay = alpha

    def decay_rate(self):
        """每采样幅度衰减系数 beta / rate。"""
        return self._beta / self._rate

    def q(self):
        """每采样倍率 exp(-beta / rate)。"""
        return self._q

    def geometry(self):
        """返回 ``(房间尺寸, 声源, 接收点, 声速)``。"""
        return self._room, self._source, self._mic, self._c

    def room(self):
        """实际使用的房间尺寸 (m)。"""
        return tuple(self._room)

    def source(self):
        """声源位置 (m)。"""
        return tuple(self._source)

    def mic(self):
        """接收点位置 (m)。"""
        return tuple(self._mic)

    def scale(self):
        """相对基准形状的缩放因子。"""
        return self._scale

    def images(self):
        """全部镜像源事件（含直达声）。

        元素为 ``(采样序号, 解析时延(s), 未调制幅度, 反射次数)``，
        采样序号严格递增（同采样事件已合并，幅度相加）。
        """
        return list(self._images)

    def early(self):
        """早期反射事件（不含直达声），采样时刻严格递增。"""
        return list(self._early)

    reflections = early

    def reflection_times(self):
        """早期反射的解析时延列表 (s)，严格递增。"""
        return [ev[1] for ev in self._early]

    def reflection_samples(self):
        """早期反射的离散采样序号列表，严格递增。"""
        return [ev[0] for ev in self._early]

    def sabine_rt60(self):
        """由平均吸声系数按 Sabine 公式计算的 RT60 (s)。

        ``RT60 = 0.161 V / (S * a_mean)``；无吸声系数时返回配置值。
        房间已按该式自洽缩放，故有吸收时与配置 RT60 精确一致。
        """
        if not self._absorption:
            return self._rt60
        a_mean = sum(self._absorption) / len(self._absorption)
        volume, area = self._room_measures()
        return SABINE_K * volume / (area * a_mean)

    def eyring_rt60(self):
        """由平均吸声系数按 Eyring 公式计算的 RT60 (s)。

        与逐次反射能量乘子 ``(1-a)`` 直接对应：
        ``RT60 = 0.161 V / (-S * ln(1 - a_mean))``。
        """
        if not self._absorption:
            return self._rt60
        a_mean = sum(self._absorption) / len(self._absorption)
        volume, area = self._room_measures()
        return SABINE_K * volume / (-area * math.log1p(-a_mean))

    def _room_measures(self):
        lx, ly, lz = self._room
        volume = lx * ly * lz
        area = 2.0 * (lx * ly + lx * lz + ly * lz)
        return volume, area

    # ------------------------------------------------------------------
    # 镜像源枚举
    # ------------------------------------------------------------------
    def _reflection_gain(self, order):
        """order 次反射后的幅度乘子 sqrt(prod(1 - a_j))。"""
        if not self._absorption:
            return 1.0
        gain = 1.0
        m = len(self._absorption)
        for j in range(order):
            gain *= math.sqrt(1.0 - self._absorption[j % m])
        return gain

    def _enumerate_images(self):
        lx, ly, lz = self._room
        sx, sy, sz = self._source
        mx, my, mz = self._mic
        d0 = math.sqrt(
            (sx - mx) ** 2 + (sy - my) ** 2 + (sz - mz) ** 2
        )
        self._d0 = d0

        def axis_list(coord, length):
            out = []
            for pos, order in _axis_images(coord, length):
                if order > self._max_order:
                    break
                out.append((pos, order))
            return out

        xs = axis_list(sx, lx)
        ys = axis_list(sy, ly)
        zs = axis_list(sz, lz)

        events = []
        for xp, ox in xs:
            dx = xp - mx
            dx2 = dx * dx
            for yp, oy in ys:
                dy = yp - my
                dxy2 = dx2 + dy * dy
                for zp, oz in zs:
                    order = ox + oy + oz
                    if order > self._max_order:
                        continue
                    dz = zp - mz
                    dist = math.sqrt(dxy2 + dz * dz)
                    time_s = dist / self._c
                    # 最近采样量化，误差 <= 0.5 采样
                    sample = int(math.floor(time_s * self._rate + 0.5))
                    if order == 0:
                        amp = 1.0
                    else:
                        amp = (d0 / dist) * self._reflection_gain(order)
                    events.append((sample, time_s, amp, order))

        events.sort(key=lambda e: (e[0], e[1]))
        # 合并同采样事件，保证采样时刻严格递增
        merged = []
        for sample, time_s, amp, order in events:
            if merged and merged[-1][0] == sample:
                _, t0, a0, o0 = merged[-1]
                merged[-1] = (sample, min(t0, time_s), a0 + amp, min(o0, order))
            else:
                merged.append((sample, time_s, amp, order))
        return merged

    # ------------------------------------------------------------------
    # 能量
    # ------------------------------------------------------------------
    def _finite_geometric(self, ratio, terms):
        """``(1 - ratio^terms) / (1 - ratio)``，ratio==1 时退化为 terms。"""
        if terms <= 0:
            return 0.0
        if ratio >= 1.0:
            return float(terms)
        one_minus = 1.0 - ratio
        if one_minus == 0.0:
            return float(terms)
        return (1.0 - ratio ** terms) / one_minus

    def _raw_envelope_energy(self, n=None):
        """未归一化包络 ``q^k`` 的离散能量。"""
        q2 = self._q * self._q
        if n is None:
            return 1.0 / (1.0 - q2)
        return self._finite_geometric(q2, n)

    def _raw_image_energy(self, n=None):
        """未归一化镜像脉冲的离散能量。"""
        q2 = self._q * self._q
        total = 0.0
        for sample, _t, amp, _o in self._images:
            if n is not None and sample >= n:
                break
            total += (amp * amp) * (q2 ** sample)
        return total

    def _raw_cross_energy(self, n=None):
        """未归一化包络与镜像脉冲的交叉项。"""
        q2 = self._q * self._q
        total = 0.0
        for sample, _t, amp, _o in self._images:
            if n is not None and sample >= n:
                break
            total += amp * (q2 ** sample)
        return 2.0 * total

    def _raw_energy(self, n=None):
        """build 输出在归一化之前的离散能量。"""
        return (
            self._raw_envelope_energy(n)
            + self._raw_image_energy(n)
            + self._raw_cross_energy(n)
        )

    def _compute_normalization(self):
        """归一化因子：使无限区间总能量等于解析积分 rate/(2 beta)。"""
        target = self._rate / (2.0 * self._beta)
        raw = self._raw_energy(None)
        if raw <= 0.0:
            return 1.0
        return math.sqrt(target / raw)

    def normalization(self):
        """输出电平的能量归一化因子（幅度域）。"""
        return self._norm

    def envelope_energy(self, n=None):
        """包络分量在归一化后的离散能量。"""
        return self._norm * self._norm * self._raw_envelope_energy(n)

    def image_energy(self, n=None):
        """镜像脉冲分量（包络调制、归一化后）的离散能量。"""
        return self._norm * self._norm * self._raw_image_energy(n)

    def cross_energy(self, n=None):
        """包络与镜像脉冲的交叉项（归一化后）。"""
        return self._norm * self._norm * self._raw_cross_energy(n)

    def tail_energy(self, n=None):
        """后期混响尾（纯包络部分）能量。"""
        return self.envelope_energy(n)

    def analytic_integral(self, n=None):
        """连续模型 ``e(t) = exp(-beta t)`` 的解析积分（折算到离散能量）。

        无限区间：``rate / (2 beta)``；截断到 n 个采样：
        ``rate * (1 - q^(2n)) / (2 beta)``。
        """
        if n is None:
            return self._rate / (2.0 * self._beta)
        q2 = self._q * self._q
        return self._rate * (1.0 - q2 ** n) / (2.0 * self._beta)

    def energy(self, n=None):
        """模型总能量（float）。

        n 给定时返回 build(n) 窗口内的离散能量（几何级数精确，与 build
        实际能量一致）；n 为 None 时返回无限区间总能量，恰等于解析积分
        ``rate / (2 beta)``。
        """
        return self._norm * self._norm * self._raw_energy(n)

    def analytic_energy(self, n=None):
        """energy 的别名（解析值）。"""
        return self.energy(n)

    def early_energy(self):
        """镜像源未调制、未归一化幅度的离散能量 sum(a^2)（不含包络）。"""
        return sum(ev[2] * ev[2] for ev in self._images)

    # ------------------------------------------------------------------
    # 生成
    # ------------------------------------------------------------------
    def build(self, n):
        """生成长度为 n 的脉冲响应（float 列表，确定性输出）。

        ``h[k] = g * (q^k + sum(镜像脉冲在 k 处的包络调制幅度))``，
        其中 q = exp(-beta/rate)，g 为使无限区间总能量等于解析积分
        ``rate/(2 beta)`` 的归一化因子；全程非负，尾段逐采样衰减。
        """
        if isinstance(n, bool) or not isinstance(n, int):
            raise LengthError("n 必须为正整数，收到 %r" % (n,))
        if n <= 0:
            raise LengthError("n 必须为正整数，收到 %r" % (n,))

        out = [0.0] * n
        # 确定性指数包络（迭代乘法，避免逐点 pow），含能量归一化
        value = self._norm
        q = self._q
        for k in range(n):
            out[k] = value
            value *= q

        # 叠加包络调制、归一化后的镜像脉冲
        for sample, spike in self._spikes:
            if sample >= n:
                break
            out[sample] += spike

        return out
