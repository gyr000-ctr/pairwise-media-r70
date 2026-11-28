"""audiogranular 核心 API（初始未实现，仅标准库）。"""


class Granular:
    def __init__(self, rate, density, grain, seed):
        """构造"""
        raise NotImplementedError

    def schedule(self, n):
        """调度时刻"""
        raise NotImplementedError

    def process(self, samples):
        """合成"""
        raise NotImplementedError
