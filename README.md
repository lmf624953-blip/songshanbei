# 嵩山杯 MiniMax-H3 FL2VA

`main` 提供基础适配和八卡优化运行入口。公开 A 默认使用九齿长注意力、七进程 VAE 解码和 RGB 直传。显存余量不足时，在同一入口添加 `--profile low-vram`，使用四卡条件编码和线程式 VAE 解码。两种配置均执行完整 FL2VA，沿用一次预热和三次正式计时。[从主分支复现](h3/docs/optimized-reproduction.md)

- [基础环境安装与原入口](h3/README.md)
- [框架源码与上游版本](h3/frameworks/UPSTREAM.json)
- [此前的默认配置验收提交](https://github.com/lmf624953-blip/songshanbei/commit/8efa7c9a000d6b82b50cfd214aba63ba897d9804)
- [离线依赖 Release](https://github.com/lmf624953-blip/songshanbei/releases/tag/h3-source-cache-v1)

源码位于 `h3/`。复测用编译产物、参考成片和运行日志存放在个人工作目录或固定归档。
