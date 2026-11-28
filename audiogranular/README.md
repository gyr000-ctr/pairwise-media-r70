# audiogranular

## 题面（可直接粘贴）

颗粒合成（调度 + 窗函数）。约束：颗粒按密度调度且相邻颗粒起点间隔与解析式 ≤1e-9；每颗粒用 Hann 窗且窗和满足 COLA（≤1e-12）；重叠区能量不随密度线性增长（归一化）；同种子可复现；100 万样本不超过 900 ms；非法密度可区分报错。 工作目录为仓库内的 audiogranular/。 验收：cd audiogranular && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiogranular && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
