# 热轧钢带划痕复核

双击根目录 steel.bat，或在已运行的服务首页选择「钢带划痕复核」。启动器使用本机随机端口，沿用原服务的模型与数据库配置。关闭终端停止服务。

选择 data/public/neu-det/samples 中的验证图，可一次多选。相机单拍取中心正方形。每张图缩放到 200 × 200 灰度纹理，建议拍摄同等视野的局部，避免整件背景、反光和失焦。单拍后自动关闭。连续采样每帧完成后等待 1 秒，最多 60 帧，停止后当前请求仍可能返回。请在采样前确认取景。照片与结果仅在页面会话内保留，刷新前请导出 CSV。服务端不写入生产检测记录。

## V2 方向与候选框

对行、列投影互换前后的两次评分取均值。疑似图通过白顶帽、闭运算和连通域提取明亮细长区域。暗划痕、强反光、相邻或断续划痕可能漏框、合框或重复框。CSV 中每框为 [左, 上, 右, 下]，坐标相对于解码图，原点在左上，右和下不含边界。像素尺寸包含留白，不能作为缺陷物理尺寸。

使用同一验证集指导方向修正，结果不能代替独立测试。原图与顺时针旋转 90° 各自均检出 60/60，误报其他缺陷 2/300。原图 163 个候选框按 IoU 从高到低一对一匹配，IoU ≥ 0.5 命中 121 个划痕标注中的 100 个。框精确率 61.3%，框召回率 82.6%。逐图见 reports/steel_v2.csv。

复测命令为 python -m scripts.evaluate_steel data/public/neu-det/neu.zip reports/steel_v2.csv 。

## V1 历史基线与适用范围

使用东北大学 NEU-DET 的 Kaggle 版本，按图像目录划分 1440 张训练、360 张验证。按文件名匹配 XML（crazing_240 的标注和图像分属不同目录）。使用三尺度梯度方向、强度分位数、行列投影与高斯核岭回归。分数阈值 0.5，不作为概率解释。

在 60 张划痕图上，原 best.onnx（8681c7f726d5，阈值 0.25）报划痕 0 张，steel-ridge-v1 检出 51 张。另 300 张其他缺陷图中，原模型报划痕 0 张，新模型误报 3 张。新模型召回率 85%，精确率 94.4%。逐图结果见 reports/steel_validation.csv，1 表示划痕。重点复查 scratches_255 至 260、292、295、298 和 inclusion_273、288、296。

该验证集没有良品，无法评估良品误剔率。不能直接控制 PLC 或认定 OK。V1 整图筛查不输出位置、长度或深度。上线前按工件和批次独立采集真实良品及缺陷，覆盖不同光照方向、速度、表面处理与划痕宽度，再验证漏检和误剔。建议对照低角度暗场和交叉偏振。

## 复现

在项目根目录执行 python -m scripts.train_steel data/public/neu-det/neu.zip 会重新训练并覆盖 src/service/steel.npz，重启服务加载。仅使用可信数据。原始数据仅供本地实验，使用和分发前请核对来源条款。

- https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm
- https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database
- https://www.edmundoptics.com/knowledge-center/application-notes/illumination/choose-the-correct-illumination
