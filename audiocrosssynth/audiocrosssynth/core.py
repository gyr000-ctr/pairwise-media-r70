"""audiocrosssynth 核心 API（初始未实现，仅标准库）。"""


class CrossSynth:
    def __init__(self, frame, hop, order):
        """构造"""
        raise NotImplementedError

    def envelope(self, samples):
        """包络"""
        raise NotImplementedError

    def cross(self, a, b):
        """交叉合成"""
        raise NotImplementedError
