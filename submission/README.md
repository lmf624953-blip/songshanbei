# zhy_opt 提交与下载说明

本目录依据《MiniMax-H3_InfiniLM_InfiniCore_赛题完整整理.pdf》第 11、12 条整理。Git 分支保存可审阅的源码、补丁、脚本、报告和精选原始证据；Release 保存可下载、解包、离线重建的完整工程包。

## 文件如何划分

| 材料 | Git 中的位置或获取方式 | 用途 |
|---|---|---|
| 本队适配与优化源码 | `songshan_h3/`、`scripts/` | 实际推理入口、九齿算子、宿主桥接、构建和验证 |
| 公共组件改动 | `patches/`、`experiments/ninetoothed/` | InfiniLM、InfiniCore、NineToothed、Triton 补丁；后者包含已采用与实验方案，采用关系以构建脚本和报告为准 |
| 固定版本及依赖说明 | `env/` | 六个上游版本、模型内容哈希、离线依赖哈希、环境与机器配置模板 |
| 测试输入与实验 | `samples/`、`experiments/` | 已公开的输入样例、批量测试配置、优化与回归实验 |
| 技术报告与结果 | `docs/`、`benchmarks/`、`THIRD_PARTY_NOTICES.txt`、`licenses/` | 方法、性能与质量权衡、已知限制、第三方许可 |
| 原始视频及运行日志 | `submission/evidence/` | r9 五用例入口验收和 r8 八卡最终配对；保留原报告、视频、日志及哈希清单 |
| 完整离线工程及全部证据 | 下方 GitHub Release 附件 | 包含固定上游源码、80 项离线依赖、10 组生成证据及构建脚本 |
| 离线包身份及历史验证记录 | `submission/release/` | 原始包清单、SHA-256 和既有完整性验证记录 |

不将模型权重、完整模型数据目录、虚拟环境、已安装依赖、编译产物、缓存、源码构建副本、全部临时输出和失败实验杂项加入 Git。`env/machine.local.sh` 是本机路径绑定，使用 `env/machine.local.example.sh` 或配置脚本重新生成。公开输入样例用于回归；赛方固定模型及数据仍从统一目录读取，不重复上传。

## 完整离线工程包

[下载 Release：zhy_opt 离线交付](https://github.com/lmf624953-blip/songshanbei/releases/tag/zhy-opt-submission-20261130)

- 工程包：`h3-submission-20261127-final.tar.gz`，1,980,299,012 字节。
- SHA-256：`77eddcfc91151c9a2c43d1d957b99ac5be77527efca5d3c92834ec6ce4e2a97d`。
- 工程包源码提交：`923299100cd520d4aecd0f4048ba532327088b9e`，保留既有冻结包，不重新混入此次上传说明。
- 附件同时提供原始包清单、验证记录、校验文件和 Git bundle 历史备份。
- 包内不含模型权重。GitHub 自动生成的 Source code 压缩包只有分支源码，完整离线重建须使用上面的具名工程包。

```bash
curl -fL --retry 3 -o h3-submission-20261127-final.tar.gz \
  https://github.com/lmf624953-blip/songshanbei/releases/download/zhy-opt-submission-20261130/h3-submission-20261127-final.tar.gz
echo '77eddcfc91151c9a2c43d1d957b99ac5be77527efca5d3c92834ec6ce4e2a97d  h3-submission-20261127-final.tar.gz' | sha256sum -c -
tar -xzf h3-submission-20261127-final.tar.gz
cd h3_submission
python3 scripts/configure_release.py \
  --storage=/你的独立持久目录/h3-runtime \
  --python-base=/你的Python311/bin/python3.11 \
  --model=/赛方提供的MiniMax-H3 \
  --dtk=/public/software/compiler/dtk-26.04 \
  --gcc=/public/software/compiler/gcc-11.4.0
bash scripts/rebuild_offline.sh
```

目标机器需提供匹配的国产加速卡、驱动、DTK 26.04、GCC 11.4、Python 3.11 和统一模型目录。构建和设备验收步骤见根目录 README；SLURM 分区按目标集群修改。首次生成可能包含编译时间，不能用于宣称稳态加速。

## 精选验收证据

- `evidence/evidence-clean-r9-entry-20261127/`：全新目录离线重建后的实际入口五用例，含五个视频、会话记录、比较结果、构建与生成日志。
- `evidence/evidence-final-r8-paired-20261127/`：同轮完整预热后的八卡配对，原始视频与计时记录。
- 两组 `manifest.json` 中的 `bytes` 和 `sha256` 可逐项核对。原始报告中的绝对路径保留作为来源证据，仓库副本按清单中的相对 `path` 查找。
- 性能记录为 636.234 → 488.999 秒，速度 1.30110×；候选本地参考 SSIM 95.64521%，恢复版 96.41922% / 96.68609%。这些是既有本地实验，不代表赛方验收，也不宣称画质提升。
- 全部十组生成证据和额外原始验证材料位于离线包 `evidence/`。此次整理只校验并复制证据，不重新执行昂贵的八卡推理。

本分支保留原工程的开发提交历史。此次 GitHub 整理仅新增交付索引、精选证据和忽略规则，并停止跟踪本机配置；模型计算源码及既有报告保持原版本。
