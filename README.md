# 嵩山杯 MiniMax-H3 FL2VA

**在 InfiniFabric 复测请从 `wzx-opt` 开始。** 该版本在八张 BW1000 上用公开 A 完成一轮预热、三轮正式计时，含 MP4 写出的端到端均值为 **93.707 秒**。复测页面集中提供运行脚本、源码、固定构建产物和成片校验。[官方八卡复测说明](https://github.com/lmf624953-blip/songshanbei/blob/wzx-opt/optimization/wzx-opt/README.md) · [三轮原始计时](https://github.com/lmf624953-blip/songshanbei/blob/adecd7404f9a739593948672db07e7c528ecdafb/optimization/wzx-opt/evidence/public-a-timing.json)

## 分支索引

| 分支 | 用途 | 入口 |
| --- | --- | --- |
| `wzx-opt` | 官方八卡复测和交付 | [运行与构建说明](https://github.com/lmf624953-blip/songshanbei/tree/wzx-opt/optimization/wzx-opt) |
| `xsh-opt` | 七进程 VAE、分片优化及实验记录 | [版本说明](https://github.com/lmf624953-blip/songshanbei/tree/xsh-opt) · [公开 A 复测口径](https://github.com/lmf624953-blip/songshanbei/blob/xsh-opt/optimization/%E5%85%AC%E5%BC%80A%E8%80%97%E6%97%B6%E5%A4%8D%E6%B5%8B%E8%AF%B4%E6%98%8E.md) |
| `main` | 项目索引、基础框架源码和环境安装 | [环境安装与验收](h3/README.md) |
| `submission-20261111` | 2026-11-11 提交快照 | [提交快照](https://github.com/lmf624953-blip/songshanbei/tree/submission-20261111) |
| `rebuild-validation-20261111` | 2026-11-11 独立重建验证 | [重建记录](https://github.com/lmf624953-blip/songshanbei/blob/rebuild-validation-20261111/h3/README.md) |

各分支的成绩按各自记录的节点、运行环境和计时口径阅读。对照端到端结果时，请同时核对预热次数和计时是否包含 MP4 写出。

## 环境和源码

- InfiniCore、InfiniLM、九齿等已适配源码位于 `h3/frameworks/`，组件来源和固定提交见 [上游清单](h3/frameworks/UPSTREAM.json)。
- 安装步骤、平台模型路径和验收命令见 [环境安装与验收](h3/README.md)，校验后的离线依赖输入可通过 [重建输入 Release](https://github.com/lmf624953-blip/songshanbei/releases/tag/h3-source-cache-v1) 获取。
- 2026-11-11 的环境、内核构建和推理记录保存在 [历史验收](h3/evidence/new-environment-20261111/README.md)。
