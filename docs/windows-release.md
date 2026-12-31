# Defect Vision · Windows 便携版

## 下载安装

面向 Windows 10/11 64 位（实际桌面系统兼容性尚需实机验收）。便携版由 GitHub Actions 的 **Windows portable package**
工作流在 Windows x64 上构建，并经过关闭服务、图片上传、查询历史、报告以及
合成 ONNX 测试模型的接口验证后才会上传构建产物。如果工作流还没有成功运行，
就暂时没有已验证的安装包，本说明不代表已发布 Release。

1. 在 GitHub 仓库的 **Actions** 中打开最近成功的 Windows portable package 工作流。
2. 下载该工作流的 **DefectVision-Windows-x64** Artifact（GitHub 登录后可下载）。
   如后续维护者发布了 Release，可从 Release 下载同一份 ZIP。
3. 退出压缩包预览，解压外层 Artifact，再完整解压其中的
   `DefectVision-Windows-x64.zip`。保留 `DefectVision` 整个文件夹，
   不要单独移动 `DefectVision.exe`。
4. 双击 `DefectVision.exe`，选择 **模拟体验**，点击 **启动并打开浏览器**。
   第一次启动可能略慢。画面打开后使用内置样图或自己选择图片。
5. 用完点击启动器的 **停止并退出**。单独关闭浏览器不等于关闭检测服务。

正常使用不需要安装 Python、Docker、数据库、CUDA，也不需要提供 AI Key，
无需在命令窗口输入操作指令。应用启动后仅监听本机随机端口
（127.0.0.1），不提供远程服务和用户认证，不要通过反向代理将其暴露到公网。

此包没有代码签名，系统可能提示未知发布者。不要关闭系统安全防护；
应先从确认过的 GitHub 来源下载，核对 ZIP 的 SHA-256，再决定是否运行。
若缺少 VC++ 运行库，请从微软官方渠道安装 x64 Visual C++ 运行库。

## 两种运行模式

- **模拟体验**：不含训练权重，Mock 结果由程序生成，不反映图片真实缺陷，
  不得用于质检或良率计算。使用临时 SQLite 数据库，正常退出会清理本次数据。
- **真实模型**：选择可信本地兼容的 ONNX 模型文件。在模型里没有有序类别
  元数据时，在界面填写与训练顺序完全一致的类别（英文逗号分隔）。
  固定输入尺寸可留空自动识别；动态输入尺寸必须填写训练用的正方形图像尺寸。
  只支持项目声明的兼容检测/分割输出格式，不接受任意 ONNX 文件。
  加载失败直接报告错误，绝不自动降级成 Mock。
  请退出重新启动以切换模型或模式。

真实检测数据保存在 Windows 账户的
`%LOCALAPPDATA%\DefectVision\real-inspections`，与 Git 仓库和模拟数据分离。
图片和结果不会发送给大模型，生成报告使用本地模板。删除或移动便携包不等于
删除真实检测记录；归档和清理请单独处理。程序日志位于
`%LOCALAPPDATA%\DefectVision\launcher.log`，问题反馈时请注意日志可能含本地路径。

钢带复核模型及训练数据均未打包，钢带单独功能需要另行准备所需模型；
便携包主要提供通用检测流程。

## 开发者：本地构建与验证

PyInstaller 必须在目标 Windows x64 系统上构建，不能通过 Linux 生成 Windows EXE。
在 Windows Python 3.11 x64 的开发环境中使用：

```powershell
python -m pip install -r packaging/requirements-windows.txt
python -m pip install "onnx>=1.17,<2"
python -m PyInstaller --noconfirm --clean packaging/DefectVision.spec
python packaging/smoke_portable.py dist/DefectVision/DefectVision.exe
```

实际构建产物位于 `dist/DefectVision`；包含应用、Python 运行时和依赖，
不含权重、训练数据、工作区图片、旧数据库、简历或密钥。包内包含依赖版本、源码提交号和构建依赖的许可证/声明。
工作流验证默认 Mock 及生成的常量输出 ONNX 运行时，后者只证明加载和解码流程，
不证明任何真实工业检测准确率。界面实机点击、不同 Windows 版本及不同驱动环境
仍需用户验收。工作流只保存构建产物，不自动发布 GitHub Release。
