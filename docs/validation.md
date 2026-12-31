# 可信检测验证：按工件留出、按条件统计

没有真实数据与兼容的 ONNX 权重，不能得出实际准确率。本仓库不提供样本或训练权重，这个工具也**拒绝 Mock 检测器**。已有历史报告只是当时的数据条件，不代表实际生产性能。

## 先收集样本

1. 给每件真实工件唯一编号，例如 `M001`。同一物理件的所有视角/光源都归一个工件号。
2. 分别拍摄良品与缺陷件，至少记录材质与光源；例如同一材质各做侧光、顶光和背光的配对对照。不要把纸面笔迹当成真实钢件划痕。
3. 用实际检测业务要求定义缺陷标准、独立人工标注每张图上的所有可见缺陷。每个缺陷只标一次，良品图明确保存空标签文件。
4. **先按物理工件分训练/验证/测试，再拍或整理图片。** 同一工件不得跨集合；重拍、裁剪或增强图也必须在原集合。确保新批次、新光照和真实良品均有独立样本，而非只扩同一工件的照片。
5. 在验证集锁定阈值，再独立测试一次。根据测试结果修改模型/阈值后，原测试集已经参与开发，需要再留新工件重新测试。

## 准备清单（Excel/WPS）

复制 [空白 CSV 模板](validation-manifest.csv) 到包含图片/标签的本地数据目录（项目内建议放在 `data/validation/`，默认被 Git 忽略），在 Excel 编辑，保存为 CSV UTF-8。每行是一张图片，所有字段必填：

| 列 | 含义 |
|---|---|
| image | 相对 CSV 文件的图片路径（亦可绝对路径） |
| label | 对应 YOLO 标签 txt；分割多边形或归一化 xywh 皆可，空文件代表经人工确认的良品 |
| workpiece | 唯一物理工件编号，所有视角使用相同编号 |
| split | train / val / test，必须包含真实的训练清单和待评估集合 |
| material | 实际材质；不要把不明材质归入已知组 |
| light | 光源类型，建议 side / top / back 等固定命名 |
| truth | good / defect；与标签一致，不能用模型输出充当真值 |

例（这些是字段格式示意，不是实测数据）：

```csv
image,label,workpiece,split,material,light,truth
images/M001_side.jpg,labels/M001_side.txt,M001,train,steel,side,defect
images/M011_top.jpg,labels/M011_top.txt,M011,val,steel,top,good
images/M020_side.jpg,labels/M020_side.txt,M020,test,steel,side,defect
images/M020_top.jpg,labels/M020_top.txt,M020,test,steel,top,defect
images/M021_side.jpg,labels/M021_side.txt,M021,test,steel,side,good
```

导入时查实际文件、类别范围、显式标签、工件号跨集合、完全相同图片和良品/缺陷标签矛盾。注意：完全相同文件的 SHA256 只能识别完全重复，不能证明裁剪增强和不同角度是否同源，物理工件号准确性必须由采集者保证。

## 实际运行

**图形界面（Windows/PyCharm）**：打开项目，在 PyCharm 选择已装 OpenCV、NumPy、ONNX Runtime 的解释器（依赖见 requirements.txt），右击 `scripts/validate_dataset.py`，点击“运行”，不传参数。依次选择本地 CSV 和可信的兼容 ONNX 模型，填写类别顺序、保存模型导出的输入尺寸、固定阈值、集合及输出目录。程序默认框 IoU 为 0.5，不会联网、不会改数据库、不会自动调参。

开发者也可使用命令：

```bash
python scripts/validate_dataset.py --manifest data/validation/manifest.csv --audit-only
python scripts/validate_dataset.py --manifest data/validation/manifest.csv --model models/best.onnx --imgsz 1280 --conf 0.25 --iou 0.5 --split test --output data/validation/test-run-001
```

自定义模型类别的顺序必须与训练数据和服务检测器一致；以兼容模型文档为准。数据解码失败、权重缺失、模型输出不合法会终止整次验证，不会把失败样本当良品或跳过。输出目录须为新目录，防止覆盖旧结果。

## 报告怎么看

- `summary.md`：总体、按光源/材质/组合统计，列出工件、图像、真实缺陷图、真实良品图及分子/分母。
- `report.json`：完整模型/清单/数据摘要、置信度、IoU、划分、类别、时间，图像与工件混淆计数、实例 TP/FP/FN、按类结果。
- `images.csv`：逐图结果，含哈希供核对。报告默认保存在本地，不要上传原始工业样本或敏感图片路径。

图像级漏检率 = 真实缺陷图却判为 OK 的图数 / 真实缺陷图数。过杀率 = 真实良品图却判 NG 的图数 / 真实良品图数。

**缺陷级漏检率** = 未与任何同类预测框匹配的真实缺陷数 / 总真实缺陷数；同类且框 IoU ≥ 0.5、严格一对一最大匹配。一个真实缺陷不能让多个预测同时算 TP，错类及未匹配的预测均计 FP。若一张图两条划痕只检出一条，图像级仍可能正确 NG，但缺陷级漏检是 1/2。实例精确率 = 匹配数 / 预测数；这不是分割轮廓的 mask IoU，也不是 YOLO mAP。

工件级统计采用“该工件已拍图像中任一真实缺陷/预测缺陷即 NG”的明确聚合协议，只适用于这套采集流程。多张照片不意味着更多独立工件；光源组合不同、工件组成不同的统计不能直接作因果比较。零分母输出 null/N/A，不是 0%。

**验收**：由实际业务约定允许漏检/过杀上限、材质、光源、最低样本量和复检规则；没有良品、样本量极少或只用训练/调参数据，不能作为投产通过证据。建议随机抽样由另一人复核标签，逐图分析错检后再用新工件重新验证。模型能力和真实工况必须由新增实拍数据证明，不应根据合成测试 fixture 夸大。
