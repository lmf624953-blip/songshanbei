# 嵩山杯 MiniMax-H3 FL2VA

`main` 提供基础适配和八卡优化运行入口。八卡优化版使用九齿长注意力、七进程 VAE 时间窗解码和 RGB 张量直传。在 InfiniFabric 上完成的一次预热、三轮公开 A 复测，稳态均值为 **83.948 秒**，包含 MP4 写出。[从主分支复现](h3/docs/optimized-reproduction.md) · [官方实测](https://tools.infinitensor.com/compute/scheduler/#/files?path=wzx-opt-84s-release-BnJ2eaCq%2Fpublic-a)

- [基础环境安装与原入口](h3/README.md)
- [框架源码与上游版本](h3/frameworks/UPSTREAM.json)
- [固定的八卡验收版本](https://github.com/lmf624953-blip/songshanbei/tree/wzx-opt-84s-acceptance)
- [离线依赖 Release](https://github.com/lmf624953-blip/songshanbei/releases/tag/h3-source-cache-v1)

源码位于 `h3/`。复测用编译产物、参考成片和运行日志存放在个人工作目录或固定归档。
