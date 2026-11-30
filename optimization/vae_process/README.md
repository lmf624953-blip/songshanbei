# VAE 进程调度插件

插件只在 H3_VAE_PROCESS_WORKERS 已设置时安装。每个子进程通过 ROCR_VISIBLE_DEVICES 只看到一张物理卡，主进程通过匿名管道发送当前请求的 latent 时间窗并接收解码结果。

## 配置

- H3_VAE_PROCESS_WORKERS：worker 数量，84 秒版本为 7。
- H3_VAE_PROCESS_DEVICES：物理卡编号，必须与 worker 数量一一对应。
- H3_VAE_SERIAL_WARMUP=1：首个请求按 worker 顺序完成解码初始化。
- H3_VAE_MEDIA_THREADS=8：H.264 编码线程数，颜色转换由媒体适配器固定为 1。
- H3_VAE_RGB_BYTE_TRANSFER=1：启用 GPU uint8 RGB 转换。
- H3_VAE_DIRECT_RGB=1：把符合条件的 uint8 Tensor 直接交给原视频编码入口。
- H3_VAE_RGB_PROFILE=1：记录 RGB 转换和交接耗时。
- H3_VAE_PROCESS_LOG_DIR：保存 worker 日志和 PID。

H3_VAE_DIRECT_RGB=1 只对三通道、无归一化的视频输出生效。其他输出类型保留原 PIL 或 NumPy 后处理。H3_VAE_PROCESS_WORKERS 未设置时，主入口不加载插件。

## 资源和回退

worker 初始化失败、设备列表重复、模型路径无法定位或进程退出时，主请求失败并记录错误。形状切换前先回收可回收的 CUDA 和 InfiniCore 工作区，显存不足时关闭 worker 池，让调用方重新创建。新形状需要重新验证质量、显存和媒体规格。
