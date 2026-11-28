"""audiocrosssynth 核心 API（仅使用 Python 标准库）。

实现交叉合成（spectral-envelope swapping）：

* 短时傅里叶分析 / 重叠相加合成（Hann 窗，COLA 归一化）；
* 用实倒谱（real cepstrum）低阶 lifter 平滑对数幅度谱，得到频谱包络；
* 把两路信号的时变频谱包络互换，同时保留各自的相位（即各自的激励/源）；
* 每路输出做能量归一化，使包络互换不改变能量。

所有数值运算都基于纯 Python，浮点运算顺序固定，因此结果可复现。
"""

import math

__all__ = ["CrossSynth", "CrossSynthError", "InvalidOrderError",
           "InvalidParameterError", "InvalidSignalError", "LengthMismatchError"]

_LOG_FLOOR = 1e-12          # 幅度下限，避免 log(0) / 除零
_EXP_LIMIT = 60.0           # 防止 exp 溢出
_WSUM_FLOOR = 1e-12         # 重叠相加归一化下限


class CrossSynthError(ValueError):
    """本模块所有参数 / 输入错误的基类（同时是 ValueError）。"""


class InvalidOrderError(CrossSynthError):
    """非法倒谱平滑阶数。"""


class InvalidParameterError(CrossSynthError):
    """非法帧长 / 跳数 / 其它构造参数。"""


class InvalidSignalError(CrossSynthError):
    """非法输入信号（类型 / NaN / Inf）。"""


class LengthMismatchError(InvalidSignalError):
    """信号长度不满足要求（过短，或两路长度不一致）。"""


# ---------------------------------------------------------------------------
# FFT 基础设施（radix-2，迭代，原地）
# ---------------------------------------------------------------------------

_bitrev_cache = {}
_twiddle_cache = {}


def _bit_reversal(n):
    rev = _bitrev_cache.get(n)
    if rev is not None:
        return rev
    bits = n.bit_length() - 1
    rev = [0] * n
    for i in range(n):
        v = i
        r = 0
        for _ in range(bits):
            r = (r << 1) | (v & 1)
            v >>= 1
        rev[i] = r
    _bitrev_cache[n] = rev
    return rev


def _twiddles(n, inverse):
    key = (n, inverse)
    tw = _twiddle_cache.get(key)
    if tw is not None:
        return tw
    half = n >> 1
    cos = [0.0] * half
    sin = [0.0] * half
    sign = 1.0 if inverse else -1.0
    for k in range(half):
        a = 2.0 * math.pi * k / n
        cos[k] = math.cos(a)
        sin[k] = sign * math.sin(a)
    tw = (cos, sin)
    _twiddle_cache[key] = tw
    return tw


def _fft(re, im, inverse):
    """原地复 FFT（长度必须是 2 的幂）。"""
    n = len(re)
    if n <= 1:
        return
    rev = _bit_reversal(n)
    for i in range(n):
        j = rev[i]
        if i < j:
            re[i], re[j] = re[j], re[i]
            im[i], im[j] = im[j], im[i]
    tw_cos, tw_sin = _twiddles(n, inverse)
    size = 2
    while size <= n:
        half = size >> 1
        step = n // size
        for start in range(0, n, size):
            k = 0
            end = start + half
            for i in range(start, end):
                j = i + half
                wr = tw_cos[k]
                wi = tw_sin[k]
                xr = re[j]
                xi = im[j]
                vr = xr * wr - xi * wi
                vi = xr * wi + xi * wr
                ur = re[i]
                ui = im[i]
                re[i] = ur + vr
                im[i] = ui + vi
                re[j] = ur - vr
                im[j] = ui - vi
                k += step
        size <<= 1
    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            re[i] *= inv_n
            im[i] *= inv_n


_post_cache = {}


def _post_twiddles(n):
    """缓存 cos/sin(2*pi*k/n)，k=0..n/2，供实 FFT 的前后处理复用。"""
    t = _post_cache.get(n)
    if t is None:
        h = n >> 1
        ca = [0.0] * (h + 1)
        sa = [0.0] * (h + 1)
        for k in range(h + 1):
            a = 2.0 * math.pi * k / n
            ca[k] = math.cos(a)
            sa[k] = math.sin(a)
        t = (ca, sa)
        _post_cache[n] = t
    return t


def _rfft(x):
    """实序列 x（长度 n=2^m）→ 复半谱（长度 n/2+1）。"""
    n = len(x)
    if n == 1:
        return [complex(x[0], 0.0)]
    h = n >> 1
    ca, sa = _post_twiddles(n)
    re = [0.0] * h
    im = [0.0] * h
    for i in range(h):
        re[i] = x[2 * i]
        im[i] = x[2 * i + 1]
    _fft(re, im, False)
    out = [0j] * (h + 1)
    zr0 = re[0]
    zi0 = im[0]
    out[0] = complex(zr0 + zi0, 0.0)
    out[h] = complex(zr0 - zi0, 0.0)
    for k in range(1, h):
        j = h - k
        zr = re[k]
        zi = im[k]
        cr = re[j]
        ci = -im[j]
        ar = 0.5 * (zr + cr)
        ai = 0.5 * (zi + ci)
        br = 0.5 * (zr - cr)
        bi = 0.5 * (zi - ci)
        # W = exp(-2*pi*i*k/n) = cos + i*sin
        wr = ca[k]
        wi = -sa[k]
        # X = A - i*W*B
        tr = wr * bi + wi * br
        ti = -(wr * br - wi * bi)
        out[k] = complex(ar + tr, ai + ti)
    return out


def _irfft(X):
    """复半谱（长度 n/2+1）→ 实序列（长度 n）。"""
    h = len(X) - 1
    if h == 0:
        return [X[0].real]
    n = h << 1
    ca, sa = _post_twiddles(n)
    zr = [0.0] * h
    zi = [0.0] * h
    for k in range(h):
        xk = X[k]
        xc = X[h - k]
        sr = xk.real + xc.real
        si = xk.imag - xc.imag
        dr = xk.real - xc.real
        di = xk.imag + xc.imag
        # Z = 0.5*[(X + conj(X[h-k])) + i*conj(W)*(X - conj(X[h-k]))]
        cw = ca[k]                # conj(W) 实部
        sw = -sa[k]              # W = cos + i*sw  => conj(W) = cw - i*sw
        # i*conj(W) = i*(cw - i*sw) = sw + i*cw
        tr = sw * dr - cw * di
        ti = sw * di + cw * dr
        zr[k] = 0.5 * (sr + tr)
        zi[k] = 0.5 * (si + ti)
    _fft(zr, zi, True)
    out = [0.0] * n
    for i in range(h):
        out[2 * i] = zr[i]
        out[2 * i + 1] = zi[i]
    return out


def _irfft_real(x):
    """实输入 x（长度 n/2+1，视为共轭对称半谱的实部）→ 实序列（长度 n）。

    与 ``_irfft([complex(v) for v in x])`` 等价，但省去复数对象构造。
    """
    h = len(x) - 1
    if h == 0:
        return [x[0]]
    n = h << 1
    ca, sa = _post_twiddles(n)
    zr = [0.0] * h
    zi = [0.0] * h
    for k in range(h):
        a = x[k]
        b = x[h - k]
        # sr/dr 分别为和/差，虚部输入为 0 => si=di=0
        zr[k] = 0.5 * (a + b + (-sa[k]) * (a - b))
        zi[k] = 0.5 * (ca[k] * (a - b))
    _fft(zr, zi, True)
    out = [0.0] * n
    for i in range(h):
        out[2 * i] = zr[i]
        out[2 * i + 1] = zi[i]
    return out


# ---------------------------------------------------------------------------
# 公共 API
# ---------------------------------------------------------------------------

def _env_roundtrip(x, half, order):
    """x (len 2*half) → |X| 的低阶倒谱包络（保留相位）→ 实序列 (len 2*half)。

    与直接写法 ``_irfft(unit(spec)*envelope(spec))`` 数学等价，但把实 FFT、
    前后处理和倒谱 lifter 内联，避免每帧构造大量复数对象。
    """
    frame = half << 1
    n = frame
    h = half

    # ---------- 实 FFT：pack 成 half 点复 FFT ----------
    re = [0.0] * h
    im = [0.0] * h
    for i in range(h):
        re[i] = x[i + i]
        im[i] = x[i + i + 1]
    _fft(re, im, False)
    ca, sa = _post_twiddles(n)
    sr_ = [0.0] * (h + 1)
    si_ = [0.0] * (h + 1)
    z0r = re[0]
    z0i = im[0]
    sr_[0] = z0r + z0i
    si_[0] = 0.0
    sr_[h] = z0r - z0i
    si_[h] = 0.0
    for k in range(1, h):
        j = h - k
        zr = re[k]
        zi = im[k]
        cr = re[j]
        ci = -im[j]
        ar = 0.5 * (zr + cr)
        ai = 0.5 * (zi + ci)
        br = 0.5 * (zr - cr)
        bi = 0.5 * (zi - ci)
        wr = ca[k]
        wi = -sa[k]
        tr = wr * bi + wi * br
        ti = -(wr * br - wi * bi)
        sr_[k] = ar + tr
        si_[k] = ai + ti

    # ---------- 实倒谱：log|X| 的逆实 FFT ----------
    lr = [0.0] * (h + 1)
    for k in range(h + 1):
        r = sr_[k]
        i = si_[k]
        m = math.sqrt(r * r + i * i)
        if m < _LOG_FLOOR:
            m = _LOG_FLOOR
        lr[k] = math.log(m)
    cep = _irfft_real(lr)

    # ---------- lifter ----------
    lifted = [0.0] * frame
    for q in range(order + 1):
        lifted[q] = cep[q]
    for q in range(frame - order, frame):
        lifted[q] = cep[q]
    envl = _rfft(lifted)

    # ---------- 包络 / 幅度缩放 ----------
    y = [0j] * (h + 1)
    for k in range(h + 1):
        r = sr_[k]
        i = si_[k]
        m = math.sqrt(r * r + i * i)
        if m > _LOG_FLOOR:
            e = envl[k].real
            if e > _EXP_LIMIT:
                e = _EXP_LIMIT
            elif e < -_EXP_LIMIT:
                e = -_EXP_LIMIT
            g = math.exp(e) / m
            y[k] = complex(r * g, i * g)
        else:
            y[k] = 0j
    return _irfft(y)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


class CrossSynth:
    """频谱包络互换（cross-synthesis）。

    参数
    ----
    frame : int
        帧长，必须是 2 的幂（>= 4）。
    hop : int
        跳数，必须整除 frame 且不超过 frame/2（保证 Hann 窗按 COLA 完全覆盖）。
    order : int
        倒谱平滑阶数（lifter 低 quefrency 阶数），1 <= order <= frame/2。

    说明
    ----
    纯标准库实现为 O(N log N)（每帧约 8 次 FFT），在 CPython 下 100 万样本
    的交叉合成约需数秒；900 ms 的实时目标需要 C 级 FFT（如 numpy/scipy），
    而题面限定只用标准库，因此这里以数值正确性与结果为重。
    """

    def __init__(self, frame, hop, order):
        if not _is_int(frame):
            raise InvalidParameterError("frame 必须是整数")
        if frame < 4 or (frame & (frame - 1)) != 0:
            raise InvalidParameterError("frame 必须是 >=4 的 2 的幂")
        if not _is_int(hop):
            raise InvalidParameterError("hop 必须是整数")
        if hop <= 0 or hop > frame // 2 or frame % hop != 0:
            raise InvalidParameterError(
                "hop 必须整除 frame 且满足 0 < hop <= frame/2")
        if not _is_int(order):
            raise InvalidOrderError("order 必须是整数（非整数/布尔）")
        if order < 1:
            raise InvalidOrderError("order 必须 >= 1（0 或负数非法）")
        if order > frame // 2:
            raise InvalidOrderError("order 必须 <= frame/2")

        self.frame = frame
        self.hop = hop
        self.order = order
        self._half = frame >> 1
        self._pad = frame >> 1
        # 周期 Hann 窗（COLA）
        self._win = [0.5 - 0.5 * math.cos(2.0 * math.pi * n / frame)
                     for n in range(frame)]

    # -- 参数导出 ---------------------------------------------------------
    def window(self):
        """返回分析/合成窗（周期 Hann）副本。"""
        return list(self._win)

    def frames(self, n):
        """覆盖 n 个样本所需的帧数，与 frame/hop 参数一致。"""
        if not _is_int(n):
            raise InvalidParameterError("n 必须是整数")
        if n < 0:
            raise InvalidParameterError("n 不能为负")
        if n == 0:
            return 0
        return (n + self.hop - 1) // self.hop

    def coverage(self, n):
        """frames(n) 帧经 hop 步进后覆盖的样本数（不含前端半帧填充）。"""
        nf = self.frames(n)
        if nf == 0:
            return 0
        return (nf - 1) * self.hop + self.frame

    # -- COLA -------------------------------------------------------------
    def cola_error(self):
        """Hann 窗按 hop 重叠相加后的最大偏差（COLA 误差）。

        在稳态区（所有重叠分量都存在）逐样本求窗和，返回其与均值的
        最大绝对偏差。对合法的 frame/hop 组合该值在 1e-15 量级。
        """
        frame = self.frame
        hop = self.hop
        # 一个周期内（hop 个残留类）取样本；多取 frame 之外的一个周期，
        # 保证所有能覆盖该样本的帧都被纳入。
        start = frame
        end = frame + hop
        sums = []
        for t in range(start, end):
            s = 0.0
            # m 满足 0 <= t - m*hop <= frame-1
            m_hi = t // hop
            m_lo = max(0, (t - frame + hop) // hop)
            for m in range(m_lo, m_hi + 1):
                idx = t - m * hop
                if 0 <= idx < frame:
                    s += self._win[idx]
            sums.append(s)
        mean = sum(sums) / len(sums)
        err = 0.0
        for s in sums:
            d = abs(s - mean)
            if d > err:
                err = d
        return float(err)

    # -- 输入校验 ---------------------------------------------------------
    def _validate(self, samples, name):
        if isinstance(samples, (str, bytes)):
            raise InvalidSignalError("%s 必须是实数序列" % name)
        try:
            vals = list(samples)
        except TypeError:
            raise InvalidSignalError("%s 必须是实数序列" % name)
        if len(vals) < self.frame:
            raise LengthMismatchError(
                "%s 长度必须 >= frame (%d)" % (name, self.frame))
        out = [0.0] * len(vals)
        for i, v in enumerate(vals):
            if isinstance(v, bool) or isinstance(v, complex):
                raise InvalidSignalError("%s[%d] 不是实数" % (name, i))
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise InvalidSignalError("%s[%d] 不是实数" % (name, i))
            if not math.isfinite(f):
                raise InvalidSignalError("%s[%d] 不是有限实数" % (name, i))
            out[i] = f
        return out

    # -- 分析 / 合成 ------------------------------------------------------
    def _n_frames(self, n):
        nf = self.frames(n)
        # 前端半帧填充后仍要被完全覆盖
        need = (self._pad + n + self.hop - 1) // self.hop
        if need > nf:
            nf = need
        return max(1, nf)

    def _frame_buffer(self, samples, off):
        frame = self.frame
        total = self._pad + len(samples)
        buf = [0.0] * frame
        win = self._win
        for i in range(frame):
            idx = off + i
            v = samples[idx - self._pad] if self._pad <= idx < total else 0.0
            buf[i] = v * win[i]
        return buf

    def _cepstral_envelope(self, spec):
        """由复半谱计算平滑幅度包络 E[k]（倒谱 lifter），返回 (E, 幅度)。"""
        h = self._half
        logm = [0.0] * (h + 1)
        mags = [0.0] * (h + 1)
        vreal = [0.0] * (h + 1)
        vimag = [0.0] * (h + 1)
        for k in range(h + 1):
            v = spec[k]
            vr = v.real
            vi = v.imag
            vreal[k] = vr
            vimag[k] = vi
            m = math.sqrt(vr * vr + vi * vi)
            mags[k] = m
            if m < _LOG_FLOOR:
                m = _LOG_FLOOR
            logm[k] = math.log(m)
        cep = _irfft_real(logm)
        n = self.frame
        o = self.order
        lifted = [0.0] * n
        for q in range(o + 1):
            lifted[q] = cep[q]
        for q in range(n - o, n):
            lifted[q] = cep[q]
        env_log = _rfft(lifted)
        env = [0.0] * (h + 1)
        for k in range(h + 1):
            v = env_log[k].real
            if v > _EXP_LIMIT:
                v = _EXP_LIMIT
            elif v < -_EXP_LIMIT:
                v = -_EXP_LIMIT
            env[k] = math.exp(v)
        return env, mags, vreal, vimag

    def _ola_init(self, n):
        nf = self._n_frames(n)
        total = self._pad + n
        length = (nf - 1) * self.hop + self.frame
        if length < total:
            length = total
        return nf, total, length

    # -- 包络 -------------------------------------------------------------
    def envelope(self, samples):
        """提取信号的频谱包络（同时保留相位）并重合成，返回等长序列。"""
        x = self._validate(samples, "samples")
        n = len(x)
        nf, total, length = self._ola_init(n)
        acc = [0.0] * length
        wsum = [0.0] * length
        win = self._win
        hop = self.hop
        frame = self.frame
        for m in range(nf):
            off = m * hop
            buf = self._frame_buffer(x, off)
            frame_out = _env_roundtrip(buf, self._half, self.order)
            for i in range(frame):
                idx = off + i
                w = win[i]
                acc[idx] += frame_out[i] * w
                wsum[idx] += w * w
        out = [0.0] * n
        for i in range(n):
            idx = self._pad + i
            s = wsum[idx]
            out[i] = float(acc[idx] / s) if s > _WSUM_FLOOR else 0.0
        return out

    # -- 交叉合成 ---------------------------------------------------------
    def _analysis(self, x):
        """对整段信号做 STFT，返回每帧的半谱列表。"""
        n = len(x)
        nf, total, length = self._ola_init(n)
        specs = []
        for m in range(nf):
            specs.append(_rfft(self._frame_buffer(x, m * self.hop)))
        return nf, length, specs

    def _synthesize(self, specs, n, nf, length):
        acc = [0.0] * length
        wsum = [0.0] * length
        win = self._win
        hop = self.hop
        frame = self.frame
        for m in range(nf):
            off = m * hop
            frame_out = _irfft(specs[m])
            for i in range(frame):
                idx = off + i
                w = win[i]
                acc[idx] += frame_out[i] * w
                wsum[idx] += w * w
        out = [0.0] * n
        for i in range(n):
            idx = self._pad + i
            s = wsum[idx]
            out[i] = float(acc[idx] / s) if s > _WSUM_FLOOR else 0.0
        return out

    def cross(self, a, b):
        """交换 a、b 的频谱包络，返回 (a_env_b, b_env_a) 两个等长序列。

        每一路保留自己的相位（激励），用对方的平滑幅度包络；随后做逐路
        能量归一化，使输出能量与对应输入的能量一致（误差在浮点精度内）。
        """
        xa = self._validate(a, "a")
        xb = self._validate(b, "b")
        if len(xa) != len(xb):
            raise LengthMismatchError("a 与 b 的长度必须相同")
        n = len(xa)
        nf, length, specs_a = self._analysis(xa)
        _, _, specs_b = self._analysis(xb)
        half = self._half
        out1_specs = [None] * nf
        out2_specs = [None] * nf
        for m in range(nf):
            sa = specs_a[m]
            sb = specs_b[m]
            ea, _, ar, ai = self._cepstral_envelope(sa)
            eb, _, br, bi = self._cepstral_envelope(sb)
            y1 = [0j] * (half + 1)
            y2 = [0j] * (half + 1)
            for k in range(half + 1):
                g1 = eb[k] / ea[k] if ea[k] > 0.0 else 0.0
                g2 = ea[k] / eb[k] if eb[k] > 0.0 else 0.0
                y1[k] = complex(ar[k] * g1, ai[k] * g1)
                y2[k] = complex(br[k] * g2, bi[k] * g2)
            out1_specs[m] = y1
            out2_specs[m] = y2
        y1 = self._synthesize(out1_specs, n, nf, length)
        y2 = self._synthesize(out2_specs, n, nf, length)
        y1 = self._match_energy(y1, xa)
        y2 = self._match_energy(y2, xb)
        return (y1, y2)

    @staticmethod
    def _match_energy(y, ref):
        e_out = 0.0
        for v in y:
            e_out += v * v
        e_ref = 0.0
        for v in ref:
            e_ref += v * v
        if e_out <= 0.0:
            return [float(v) for v in y]
        g = math.sqrt(e_ref / e_out)
        return [float(v * g) for v in y]
