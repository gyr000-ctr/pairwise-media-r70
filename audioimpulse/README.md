# audioimpulse

## 题面（可直接粘贴）

脉冲响应生成（镜像源法 + Sabine）。约束：早期反射由镜像源法生成，时延与解析式差 ≤1 采样；反射次数可配且能量按每次反射的吸声系数衰减，衰减与 Sabine 公式的 RT60 差 ≤5%；RT60 与指数衰减系数解析对应（≤1e-9）；早期反射时刻严格递增；总能量与解析积分 ≤1%；100 万样本不超过 700 ms；非法吸声系数可区分报错。 工作目录为仓库内的 audioimpulse/。 验收：cd audioimpulse && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioimpulse && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
