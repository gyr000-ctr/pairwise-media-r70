# audiocrosssynth

## 题面（可直接粘贴）

交叉合成（频谱包络互换）。约束：源/滤波器分离用倒谱平滑且往返 ≤1e-9；包络互换后两路能量守恒（≤1%）；COLA 窗和误差 ≤1e-12；帧长与跳数参数一致（≤1e-12）；100 万样本不超过 900 ms；非法平滑阶数可区分报错。 工作目录为仓库内的 audiocrosssynth/。 验收：cd audiocrosssynth && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiocrosssynth && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
