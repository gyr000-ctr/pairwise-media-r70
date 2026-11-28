"""audiometering 核心 API（初始未实现，仅标准库）。"""


class Metering:
    def __init__(self, rate, hold):
        """构造"""
        raise NotImplementedError

    def peak(self, samples):
        """峰值"""
        raise NotImplementedError

    def rms(self, samples):
        """RMS"""
        raise NotImplementedError

    def process(self, samples):
        """带保持的表头"""
        raise NotImplementedError
