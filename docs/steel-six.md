# 钢带六类缺陷复核

双击根目录「钢带上位机.bat」，按「示例检测」看六张示例。按「图片批检」多选自己的照片，右侧逐张回看。网页版本用 steel.bat。入口只处理接近 NEU 热轧钢带的局部纹理照片，不适合直接筛查整台设备。选取方形局部并保持光照和比例稳定。检测仅使用图像像素，文件名只用于展示。

## V2 验证记录

复测同一组 360 张开发验证图。345 张的类别集合完全一致，V1 为 338 张。夹杂漏检 6 张，斑块漏检 1 张，二者各误报 1 张。该组样本参与阈值选择，没有独立测试集和无缺陷良品，不能推断实际产线精度。

| 类别 | 图像检出 / 含此类 | 其他图误报 | 匹配框 / 人工框 | 预测框 |
|---|---:|---:|---:|---:|
| 龟裂 | 60/60 | 1 | 86/162 | 203 |
| 夹杂 | 65/71 | 1 | 122/159 | 166 |
| 斑块 | 72/73 | 1 | 174/193 | 192 |
| 麻点 | 60/60 | 3 | 67/87 | 101 |
| 氧化皮压入 | 60/60 | 0 | 81/132 | 167 |
| 划痕 | 60/60 | 2 | 103/121 | 134 |

按同类 IoU ≥ 0.5 一对一匹配，全部类别合计 633/963 个预测框匹配成功，V1 为 613/1022。逐图对照 reports/steel_six_v2.csv 和 reports/steel_six.csv。建议查看 patches_249.jpg 与 pitted_surface_291.jpg，两张各有两类。inclusion_241.jpg 已识别夹杂，仍多报麻点。

V2 保留主分类结果，对可疑夹杂和斑块结合局部证据追加类别。针对低分夹杂，在已识别划痕时关闭追加规则，避免把亮纹当作夹杂；仍可能漏掉共存的夹杂。128 和 160 像素模型的重叠候选按类别加权合并，框位置回映原图后去重。龟裂增加转置视角，划痕用定位结果校正原有亮纹复核框。尺寸估算不能替代实物测量。

## V1 历史验证记录

按 NEU-DET 图像目录分 1440 张训练、360 张验证。每个 XML 中的所有类别都计入真值。338 张类别集合完全匹配（93.9%），不代表框准确率。该验证集用于开发，没有良品，无法推断良品误剔率。尤其需要检查夹杂与斑块共存的样本。例：inclusion_241.jpg 被判为麻点。

| 类别 | 图像检出 / 含此类 | 其他图误报 | 匹配框 / 人工框 | 预测框 |
|---|---:|---:|---:|---:|
| 龟裂 | 60/60 | 1 | 75/162 | 219 |
| 夹杂 | 61/71 | 1 | 118/159 | 182 |
| 斑块 | 68/73 | 1 | 172/193 | 190 |
| 麻点 | 60/60 | 3 | 67/87 | 101 |
| 氧化皮压入 | 60/60 | 0 | 81/132 | 167 |
| 划痕 | 60/60 | 2 | 100/121 | 163 |

按同类别 IoU ≥ 0.5 一对一匹配。龟裂、氧化皮压入边界不稳定，可能多框、漏框或合并，不能直接计件或用于自动分拣。逐图结果见 reports/steel_six.csv。

## 系统接口

POST /steel/screen 使用 file 表单字段。labels 为中文类别列表，允许多类或空列表。boxes 的每项为 [左,上,右,下]，右下不包含，box_labels 和 spans_px 与其逐项对应。划痕尺寸为亮纹长短轴估算，其余类别为候选框宽高。旧 scratch 字段仅指是否疑似划痕。旧接口消费方需按 box_labels 过滤划痕框。类别存在但未形成可靠候选框时仍需复核整图。

当前模型标识为 steel-six-v2。高分辨率辅助模型为 fine6.onnx。保留 steel.npz 划痕判定和提取算法。另五类使用 steel6.onnx 四向纹理分类，regions6.onnx 多尺度目标尺寸回归，未提取到中心时用纹理热图候选区域补充。两者只依赖 CPU ONNX Runtime。旧版划痕指标参见 steel.md。

## 复现

下载 [NEU-DET 数据](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)，按来源条款使用。将压缩包保存为 data/public/neu-det/neu.zip，包内包含 NEU-DET/train 和 NEU-DET/validation。示例按钮还需要把 validation/images 各子目录的 JPG 复制到 data/public/neu-det/samples 同一层。首次使用请依次训练四个模型，再复测。训练另需 PyTorch 和 ONNX，训练命令会覆盖同名模型，重启进程后生效。

    python -m pip install -r requirements.txt torch onnx
    python -m scripts.train_steel data/public/neu-det/neu.zip
    python -m scripts.train_six data/public/neu-det/neu.zip
    python -m scripts.train_regions data/public/neu-det/neu.zip
    python -m scripts.train_fine data/public/neu-det/neu.zip
    python -m scripts.evaluate_six data/public/neu-det/neu.zip reports/steel_six_v2.csv
