# 嵩山杯 MiniMax H3

本分支固定了 InfiniFabric 官方八卡公开 A 三轮均值 **93.707 秒**的 `wzx-opt` 版本。源码增量、预构建产物、复测入口和实测记录集中在同一目录。[wzx-opt 复测说明](optimization/wzx-opt/README.md)

决赛 v3 的构建、公开样例验收和长注意力剖析入口见 [v3 复现与剖析](optimization/README.md)。

完整的已适配框架源码、九齿注意力、安装入口和推理验收位于 [h3](h3/README.md)。InfiniCore、InfiniLM 等完整源码直接提交在 `h3/frameworks/`，不是压缩包或服务器本地目录；各组件上游仓库、分支与 commit 见 `h3/frameworks/UPSTREAM.json`。本仓库的 branch 和 commit 固定所有提交内容。

2026-11-11 新建个人环境已完成框架编译安装、六组内核生成、八卡注意力及官方小狗正式推理验证。SSIM 沿用 2026-11-09 相同配置的 93.485%，未冒充本轮重测；完整参考推理和比较流程保留。
