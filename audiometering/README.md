# audiometering

## 题面（可直接粘贴）

电平表（峰值/RMS/LUFS 与保持）。约束：峰值与 RMS 与解析式 ≤1e-9；保持值单调不增且保持时间可配；过载计数与超阈样本数一致（≤1e-12）；三指标对增益的响应符合 dB 线性（≤0.01 dB）；100 万样本不超过 500 ms；非法阈值可区分报错。 工作目录为仓库内的 audiometering/。 验收：cd audiometering && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiometering && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明

`audiometering.Metering(rate, hold, threshold=1.0, release=20.0)`

- `peak(samples)`：`max(|x|)`，精确线性峰值。
- `rms(samples)`：`sqrt(mean(x²))`，求和使用 `math.fsum`（正确舍入）。
- `lufs(samples)`：`-0.691 + 10·log10(mean(x²))`（BS.1770 锚定常数，未做 K 加权）。
- `process(samples)`：返回 `{"peak", "rms", "lufs", "hold"}`，其中 `hold`
  为线性峰值保持值；保持时间按样本数推进（`hold·rate` 个样本），计时耗尽后
  以 `release` dB/s 回落，输入不超过已保持峰值时单调不增。
- `overload(samples=None)`：累计 `|x| > threshold` 的样本数（严格大于，
  与超阈样本数精确一致）；传 `samples` 时只统计该序列。
- `reset()`：清零过载计数与保持状态。
- 错误：`MeteringError(ValueError)` 的子类，按原因可区分——
  `InvalidRateError` / `InvalidHoldError` / `InvalidThresholdError` /
  `InvalidReleaseError` / `EmptySamplesError` / `NonFiniteSampleError` /
  `InvalidSampleError`。
- 性能：所有逐样本运算走 C 层 `map`，100 万样本 `process` 约 50 ms。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
