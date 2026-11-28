# audiometering

## 题面（可直接粘贴）

电平表（峰值/RMS/LUFS 与保持）。约束：峰值与 RMS 与解析式 ≤1e-9；保持值单调不增且保持时间可配；过载计数与超阈样本数一致（≤1e-12）；三指标对增益的响应符合 dB 线性（≤0.01 dB）；100 万样本不超过 500 ms；非法阈值可区分报错。 工作目录为仓库内的 audiometering/。 验收：cd audiometering && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiometering && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
