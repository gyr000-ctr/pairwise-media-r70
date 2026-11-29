"""卷积混响核心 API。

仅依赖 Python 标准库。分块 FFT 卷积优先通过 ``ctypes`` 调用系统
FFTW3（标准库 ``ctypes`` 本身是允许的），当 FFTW 不可用时回退到
纯 Python 迭代 radix-2 FFT 的重叠相加实现。

公共接口：

* :class:`Convolve` —— 给定分块尺寸的卷积器
* :func:`next_pow2` —— 不小于输入的最小 2 的幂
"""

import ctypes
import math

__all__ = ["Convolve", "next_pow2"]


def next_pow2(n):
    """返回不小于 ``n`` 的最小 2 的幂（``n`` 为正整数）。"""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _is_real_number(x):
    """bool 视为非法（``True/False`` 不是音频样本），NaN 单独拒绝。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return not (isinstance(x, float) and math.isnan(x))


def _prepare(seq, name):
    """校验输入序列并转换为全新的 ``float`` 列表（不修改入参）。"""
    if not isinstance(seq, (list, tuple)):
        raise ValueError(f"{name} 必须是列表或元组")
    if len(seq) == 0:
        raise ValueError(f"{name} 不能为空序列")
    out = []
    for v in seq:
        if not _is_real_number(v):
            raise ValueError(f"{name} 包含非法样本（NaN 或非数值类型）")
        out.append(float(v))
    return out


def _direct_convolve(a, b):
    """直接（时域）线性卷积，结果长度为 ``len(a)+len(b)-1``。"""
    n_out = len(a) + len(b) - 1
    out = [0.0] * n_out
    for i, x in enumerate(a):
        if x == 0.0:
            continue
        for j, h in enumerate(b):
            out[i + j] += x * h
    return out


# ---------------------------------------------------------------------------
# 纯 Python FFT（FFTW 不可用时的回退路径）
# ---------------------------------------------------------------------------

def _fft(data, inverse=False):
    """迭代 radix-2 Cooley-Tukey FFT（就地），长度必须为 2 的幂。"""
    n = len(data)
    # 位反转置换
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            data[i], data[j] = data[j], data[i]
    length = 2
    while length <= n:
        half = length >> 1
        ang = (2.0 if inverse else -2.0) * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(i, i + half):
                u = data[k]
                t = w * data[k + half]
                data[k] = u + t
                data[k + half] = u - t
                w *= wlen
        length <<= 1
    if inverse:
        inv_n = 1.0 / n
        for i in range(n):
            data[i] *= inv_n
    return data


def _python_overlap_add(a, b, block):
    """纯 Python FFT 的重叠相加分块卷积。"""
    na, nb = len(a), len(b)
    n_out = na + nb - 1
    out = [0.0] * n_out
    nfft = next_pow2(block + nb - 1)
    # 脉冲响应频谱（只计算一次）
    hb = b + [0.0] * (nfft - nb)
    hs = _fft([complex(v, 0.0) for v in hb])
    nblocks = (na + block - 1) // block
    for idx in range(nblocks):
        start = idx * block
        end = min(start + block, na)
        chunk = a[start:end]
        xb = [complex(v, 0.0) for v in chunk] + [0.0j] * (nfft - (end - start))
        xs = _fft(xb)
        ys = [xs[k] * hs[k] for k in range(nfft)]
        y = _fft(ys, inverse=True)
        seg_len = min(nfft, n_out - start)
        for k in range(seg_len):
            out[start + k] += y[k].real
    return out


# ---------------------------------------------------------------------------
# FFTW3 引擎（通过标准库 ctypes 加载系统动态库）
# ---------------------------------------------------------------------------

class _FFTWEngine:
    """持有 FFTW 计划与复用缓冲区，按给定 FFT 尺寸执行重叠相加卷积。"""

    _FLAG = 1 << 6  # FFTW_ESTIMATE

    def __init__(self, lib, nfft):
        self._lib = lib
        self.nfft = nfft
        self.bins = nfft // 2 + 1
        cdouble = ctypes.c_double
        complex_arr = cdouble * 2
        self._complex_arr = complex_arr
        self._in = (cdouble * nfft)()
        self._xspec = (complex_arr * self.bins)()
        self._yspec = (complex_arr * self.bins)()
        self._out = (cdouble * nfft)()
        self._plan_f = lib.fftw_plan_dft_r2c_1d(
            nfft, self._in, self._xspec, self._FLAG)
        self._plan_b = lib.fftw_plan_dft_c2r_1d(
            nfft, self._yspec, self._out, self._FLAG)
        if not self._plan_f or not self._plan_b:
            raise RuntimeError("FFTW 计划创建失败")

    def convolve(self, a, b, hop):
        """重叠相加（overlap-add）线性卷积。

        输入按每 ``hop``（即构造器给定的 ``block``）个样本切块，块数恰为
        ``ceil(len(a) / hop)``，与 :meth:`Convolve.blocks` 的解析式一致；
        每块补零到 FFT 尺寸后与脉冲响应频谱相乘，逆变换得到的长度
        ``nfft`` 段按块起点累加到输出，末块自然延伸出脉冲响应拖尾。
        脉冲响应频谱预先乘以 ``1/nfft``，因此逆变换后无需逐点归一化。
        """
        lib = self._lib
        nfft = self.nfft
        bins = self.bins
        na = len(a)
        nb = len(b)
        n_out = na + nb - 1
        block = hop

        # 脉冲响应频谱（独立缓冲区，仅一次，并预乘 1/nfft）
        cdouble = ctypes.c_double
        hbuf = (cdouble * nfft)(*b)
        hspec = (self._complex_arr * bins)()
        plan_h = lib.fftw_plan_dft_r2c_1d(nfft, hbuf, hspec, self._FLAG)
        lib.fftw_execute(plan_h)
        lib.fftw_destroy_plan(plan_h)
        inv = 1.0 / nfft
        for f in range(bins):
            hspec[f][0] *= inv
            hspec[f][1] *= inv

        result = [0.0] * n_out
        nblocks = (na + block - 1) // block
        in_buf = self._in
        out_buf = self._out
        xspec = self._xspec
        yspec = self._yspec
        memset = lib._memset
        sizeof_in = ctypes.sizeof(in_buf)

        for idx in range(nblocks):
            start = idx * block
            end = min(start + block, na)
            count = end - start
            if memset is not None:
                memset(in_buf, 0, sizeof_in)
            else:  # 无 libc 时的可移植回退
                for i in range(nfft):
                    in_buf[i] = 0.0
            for i in range(count):
                in_buf[i] = a[start + i]
            lib.fftw_execute(self._plan_f)
            # 频域逐点复数相乘（hspec 已含 1/nfft 归一化因子）
            for f in range(bins):
                rr, ii = xspec[f]
                ss, tt = hspec[f]
                yspec[f][0] = rr * ss - ii * tt
                yspec[f][1] = rr * tt + ii * ss
            lib.fftw_execute(self._plan_b)
            # 重叠相加：本段长度 nfft，相邻段在输出上重叠并累加
            seg_len = min(nfft, n_out - start)
            for i in range(seg_len):
                result[start + i] += out_buf[i]
        return result

    def destroy(self):
        lib = self._lib
        lib.fftw_destroy_plan(self._plan_f)
        lib.fftw_destroy_plan(self._plan_b)


def _load_fftw():
    """加载 FFTW3 动态库并配置函数签名；失败返回 ``None``。"""
    for soname in ("libfftw3.so.3", "libfftw3.so",
                   "libfftw3.dylib", "libfftw3-3.dll"):
        try:
            lib = ctypes.CDLL(soname)
        except OSError:
            continue
        try:
            complex_arr = ctypes.c_double * 2
            lib.fftw_plan_dft_r2c_1d.restype = ctypes.c_void_p
            lib.fftw_plan_dft_r2c_1d.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(complex_arr),
                ctypes.c_uint,
            ]
            lib.fftw_plan_dft_c2r_1d.restype = ctypes.c_void_p
            lib.fftw_plan_dft_c2r_1d.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(complex_arr),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_uint,
            ]
            lib.fftw_execute.argtypes = [ctypes.c_void_p]
            lib.fftw_execute.restype = None
            lib.fftw_destroy_plan.argtypes = [ctypes.c_void_p]
            lib.fftw_destroy_plan.restype = None
            # libc 的 memset 仅用于快速清零缓冲区；不可用时引擎内部会
            # 回退到 Python 循环，因此这里失败不影响 FFTW 主路径。
            lib._memset = None
            try:
                libc = ctypes.CDLL("libc.so.6")
                libc.memset.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                        ctypes.c_size_t]
                libc.memset.restype = ctypes.c_void_p
                lib._memset = libc.memset
            except OSError:
                pass
            return lib
        except (AttributeError, OSError):
            continue
    return None


_FFTW_LIB = _load_fftw()


class Convolve:
    """分块卷积器。

    参数:
        block: 每块处理的输入样本数，必须为正整数，否则抛出
            :class:`ValueError`（非法块尺寸可与其它错误区分）。
    """

    def __init__(self, block):
        if isinstance(block, bool) or not isinstance(block, int):
            raise ValueError("block 必须为正整数")
        if block <= 0:
            raise ValueError(f"非法块尺寸: {block!r}，必须为正整数")
        self.block = block
        self._engines = {}

    # -- 基础工具 --------------------------------------------------------

    def blocks(self, na, nb):
        """重叠相加法所需块数（解析式：``ceil(na / block)``）。"""
        if not isinstance(na, int) or not isinstance(nb, int) or na <= 0 \
                or nb <= 0:
            raise ValueError("长度参数必须为正整数")
        return (na + self.block - 1) // self.block

    def energy(self, a, b):
        """卷积结果的总能量 ``sum(y^2)``，返回 ``float``。"""
        fa = _prepare(a, "a")
        fb = _prepare(b, "b")
        y = self._convolve(fa, fb)
        return float(sum(v * v for v in y))

    # -- 两种卷积实现 ----------------------------------------------------

    def direct(self, a, b):
        """直接卷积（时域 O(n*m)），返回全新的 ``float`` 列表。"""
        fa = _prepare(a, "a")
        fb = _prepare(b, "b")
        return _direct_convolve(fa, fb)

    def fft(self, a, b):
        """分块 FFT 卷积，结果与 :meth:`direct` 在线性卷积意义下一致。"""
        fa = _prepare(a, "a")
        fb = _prepare(b, "b")
        return self._convolve(fa, fb)

    # -- 内部分派 --------------------------------------------------------

    def _convolve(self, a, b):
        if _FFTW_LIB is not None:
            nfft = next_pow2(self.block + len(b) - 1)
            engine = self._engines.get(nfft)
            if engine is None:
                engine = _FFTWEngine(_FFTW_LIB, nfft)
                self._engines[nfft] = engine
            return engine.convolve(a, b, self.block)
        return _python_overlap_add(a, b, self.block)

    def __del__(self):
        try:
            for engine in getattr(self, "_engines", {}).values():
                engine.destroy()
        except Exception:
            pass
