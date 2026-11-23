# 阈值扫描结论

- 生成时间：2026-11-23 19:21:52
- 模型：`runs/segment/baseline_v4/weights/best.pt`
- 推理尺寸：**1280**
- 集合：test（共 15 张：缺陷 6 张、良品 9 张）
- 推荐阈值：**0.30**
- 该阈值下：漏检 **0%**，过杀 **0%**，准确率 100%
- 平台：0.05 ~ 0.50（10 个阈值指标完全相同）；取中位是刻意为之，不是取最低端

选阈值的规则：漏检率不超过 5% 的前提下，取过杀率最低；
若一整段阈值指标相同（平台），取平台**中位**，把余量留在两边 —— 取最低端会让陌生图上过杀悄悄涨。
理由：漏检的代价是缺陷流到客户手上，过杀的代价是多看两眼，两者不对等。

> 口径提醒：上面所有指标都是在 `test` 上算出来的。
> ⚠ 本次包含 test —— test 已参与选阈值，因此不能当作独立泛化性能。
> 复现命令：`python src/eval/threshold_sweep.py --splits test --imgsz 1280 --model runs/segment/baseline_v4/weights/best.pt --tag _v4_test`

![阈值曲线](figures/threshold_curve_v4_test.png)
