"""audioconvolve 核心 API（初始未实现，仅标准库）。"""


class Convolve:
    def __init__(self, block):
        """构造"""
        raise NotImplementedError

    def direct(self, a, b):
        """直接卷积"""
        raise NotImplementedError

    def fft(self, a, b):
        """分块卷积"""
        raise NotImplementedError
