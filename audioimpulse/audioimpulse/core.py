"""audioimpulse 核心 API（初始未实现，仅标准库）。"""


class Impulse:
    def __init__(self, rate, rt60, reflections):
        """构造"""
        raise NotImplementedError

    def build(self, n):
        """生成"""
        raise NotImplementedError

    def energy(self):
        """总能量"""
        raise NotImplementedError
