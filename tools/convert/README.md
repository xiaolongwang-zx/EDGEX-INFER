# edgex-convert

`edgex-convert` 是 EdgeX-Infer 定型架构中的模型转换组件。

职责：

- 统一模型 manifest 读取
- ONNX 中间格式管理
- backend-specific artifact 生成
- 转换日志与版本记录
- 转换后 smoke inference

当前仓库中该目录已作为固定架构的一部分保留，后续在此目录中逐步完善 CLI、脚本和容器化工具。
