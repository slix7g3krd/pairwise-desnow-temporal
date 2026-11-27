# pairwise-desnow-temporal

## 领域

游戏、图形与多媒体

## 主题

图像去雪与多帧时域积累

## 说明

雪与白物分离、纹理保护去雪、分层视差对齐。

初始状态下 `imaging/desnow.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
