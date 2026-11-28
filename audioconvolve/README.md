# audioconvolve

## 题面（可直接粘贴）

卷积混响（直接卷积 + FFT 分块）。约束：分块 FFT 卷积与直接卷积结果 ≤1e-9；重叠相加法的块数与解析式一致（≤1e-12）；非归一化脉冲响应时能量守恒（≤1%）；零脉冲为恒等（≤1e-12）；100 万样本不超过 900 ms；非法块尺寸可区分报错。 工作目录为仓库内的 audioconvolve/。 验收：cd audioconvolve && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioconvolve && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
