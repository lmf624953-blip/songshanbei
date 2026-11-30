# MiniMax-H3 FL2VA：海光八卡恢复与优化

GitHub 提交分支为 `zhy_opt`。提交文件分类、原始验收视频与日志、离线工程包下载及校验方法见 [提交与下载说明](submission/README.md)。从 GitHub 克隆的源码不含上游源码缓存和离线依赖；全新机器请下载该说明中的完整离线工程包后重建。

工程恢复自 `h3_adaptation_bundle.tar.gz`，面向 BW/gfx936、8×64 GiB、DTK 26.04。
保留指定 InfiniLM / InfiniCore 模型链路；新增数学通过 NineToothed 编译，不改权重、不量化、不减少生成工作。
比赛以所给 PDF 为依据，评分为规格 20%、相似度 30%、性能资源 30%、工程质量 20%。

## 已完成的验证

- 六个上游版本固定，63 个模型文件内容哈希通过。
- 恢复版和完整九齿组合均完成 1344×768、124 帧、24 FPS、H.264 视频及 AAC 双声道 32 kHz 音频生成。
- 完整组合八卡配对：各策略完整预热后 A/B/A/B，请求中位数 **636.303 → 504.144 秒**，耗时降低 **20.77%**。本轮头 RMS 保持原版，见 `benchmarks/complete-paired-full-generation-20261127.json`。
- r7 在新目录无源码覆盖离线重建，实际优化 CLI 连续完成公开/768²/公开三个请求，见 `benchmarks/offline-integrated-rebuild-20261126.json`。
- 窄头 RMS 四卡完整增量配对：888.426 → 855.615 秒，耗时降低 3.693%；本地参考 SSIM 96.82723% → 96.55044%，见 `benchmarks/narrow-rms-full-generation-20261127.json`。不将其乘到八卡速度比上。
- 加入窄头 RMS 的 r8 干净 CLI 三次生成及新进程六次配对全部通过。正式测量中位数 **636.234 → 488.999 秒**，速度 **1.30110×**，耗时降低 **23.14%**；见 `benchmarks/final-paired-full-generation-20261127.json`。
- 上述候选对本地参考 SSIM 为 **95.64521%**，同轮恢复版为 **96.41922% / 96.68609%**；没有画质提升结论。本轮两个测量候选的解码帧逐像素一致。
- r9 在全新目录离线重建后，八卡五用例实际入口作业 **1245975 成功结束（0:0）**：公开规格、512×768、768²、896×512/141 帧及重复公开规格全部完成。63 项模型哈希、400 项时长检查及八卡算子预检通过；数学内核与 r8 相同，见 `benchmarks/final-release-validation-20261127.json`。
- r9 公开规格请求首轮 1409.624 秒（含冷编译与追踪），末轮 489.031 秒；本地参考 SSIM 95.64521% / 95.64427%，重复 SSIM 99.51211%。加载另计，不能把首末轮差值当作稳态加速。

质量对照采用本地独立完整 KV 的 PyTorch MATH 查询分块输出，只用于质量；不使用它的慢速耗时作为性能 Baseline。
本地 SSIM 不代表赛方验收。详细方法、已完成结果和限制见 `docs/技术报告.md`。

## 使用已重建环境

主目录仍保留恢复时的旧原生库，当前候选应从独立重建目录运行：

```bash
cd /work1/share/sugonhpcapp01/zhanghengyu/songshanbei/runtime/offline-integrated-candidate-20261127-r9/h3_submission
source scripts/activate.sh
# 与已完成的五用例验收一致，后端编译缓存使用节点本地目录。
export TRITON_CACHE_DIR="$(mktemp -d /tmp/h3-manual-triton.XXXXXXXX)"
```

在已分配的八卡计算会话中执行完整公开输入：

```bash
python scripts/h3_optimized.py fl2va \
  --model-path=/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3 \
  --gpus=0,1,2,3,4,5,6,7 \
  --text="$(cat samples/minimax_h3_public/prompt.txt)" \
  --first-frame=samples/minimax_h3_public/first_frame.png \
  --num-frames=124 --steps=50 --seed=42 --height=768 --width=1344 \
  --output=outputs/manual/video.mp4
```

连续请求保留模型权重，每次完整重算条件、噪声、去噪和视频/音频输出：

```bash
python scripts/h3_optimized.py batch \
  --model-path=/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3 \
  --cases=samples/session_regression/cases.json \
  --output-dir=outputs/manual_batch
```

`fl2va` / `batch` 支持模型路径、设备、提示词、首/末帧、帧数、步数、种子、画布和输出路径。
批量文件可用 JSON 数组或 JSONL；相对图像路径相对用例文件，输出路径相对 `--output-dir`，每个请求必须使用不同输出路径。
`--help` 和 `--check-inputs` 不加载权重或设备。输出目录保留视频、配置、分阶段计时和失败记录。
50 个 sigma 节点对应参考实现的 49 次主干预测；帧数按上游 `17*n+5` 规则对齐，并记录请求和实际帧数。
对齐后的视频长度须满足上游 5–15 秒限制，例如 124 或 141 帧；无效时长在加载权重前拒绝。

登录节点可通过普通推理作业入口提交相同参数，例如从主工作区调用已经重建的环境：

```bash
sbatch \
  --export=ALL,H3_PROJECT_ROOT=/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/runtime/offline-integrated-candidate-20261127-r9/h3_submission \
  /public/home/zhanghengyu2/songshan/scripts/run_optimized.sbatch batch \
  --model-path=/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3 \
  --cases=samples/session_regression/cases.json --output-dir=outputs/my_batch
```

日志写入提交目录的 `h3-optimized-<job_id>.log`；实际输出写入重建工程下指定目录。
该作业入口默认把后端编译缓存放在节点本地临时目录，减少共享文件系统上的元数据访问；
模型、生成源码缓存、报告和视频仍使用持久目录。可用 `H3_TRITON_CACHE_DIR` 显式选择要复用的后端缓存目录。

完整优化入口默认选择注意力、融合调制、九齿辅助数学、流式完整 VAE 和窄头 RMS。
可用 `--normalization-policy=restored` 只恢复原始头 RMS；普通 `scripts/h3_infer.py` 的默认策略均为恢复版，用于明确的对照实验。

## 全新目录离线重建

工程包包含源码、补丁、固定离线依赖、原始上游仓库、测试输入、证据和报告，不包含模型权重。
目标机器需要提供 DTK 26.04、GCC 11.4、Python 3.11 基础解释器及统一模型目录。
解包后在工程根目录绑定机器路径，例如：

```bash
python3 scripts/configure_release.py \
  --storage=/你的独立持久目录/h3-runtime \
  --python-base=/你的Python311/bin/python3.11 \
  --model=/赛方提供的MiniMax-H3 \
  --dtk=/public/software/compiler/dtk-26.04 \
  --gcc=/public/software/compiler/gcc-11.4.0
bash scripts/rebuild_offline.sh
```

`--storage` 应指向新的运行时存储目录。配置脚本绑定包内上游源码和外部模型；重建禁用在线下载，重放补丁、构建原生库及宿主桥接，并核验全部模型哈希和 CPU 预处理。
完成 CPU 构建后，在本集群提交完整八卡验收：

```bash
sbatch --export=ALL,H3_PROJECT_ROOT="$PWD" scripts/run_final_candidate.sbatch
```

SLURM 脚本中的分区和日志路径按目标环境调整。完整验收依次运行实际优化 CLI 的三个完整请求，再以新进程执行两次完整预热及 A/B/A/B。
历史实验启动器也支持 `H3_PROJECT_ROOT`，实验驱动从工程自身读取；不依赖旧工作区中额外的 Python 文件。
CPU 构建成功不等于完整生成验收；以作业结束及 `outputs/final_candidate/<job_id>/validation.json` 为准。
`experiments/run_final_entry.sbatch` 另在节点本地后端缓存上运行五个合法用例，覆盖公开规格、竖屏、方形、141 帧新提示词和重复公开规格。
在 r9 的干净原生重建目录中，该五用例入口已实际成功结束；最终交付源码仅增加文档、静态证据和 37 个历史启动器的已声明路径替换。
266 个关键文件经内容哈希核对，其他关键源码与 r9 冻结一致；独立原生构建的二进制哈希不同，不宣称二进制相同。
来源与输出核对见 `benchmarks/final-source-equivalence-20261127.json`。

## 编译缓存与可选入口

默认入口准备并验证不可变的运行时副本，使用稳定工厂命名、可重绑宿主元数据、临时张量释放和紧凑调试信息。
这些缓存不保存激活、噪声、历史视频或生成答案。首次请求仍可能包含较长编译时间；稳态性能单独测量。

可选 `scripts/h3_cached.py` 与优化入口具有相同生成参数和默认数学，额外启用生成源码/ABI 的跨进程持久化。
它通过补丁 0010 在独立运行时重新装载九齿原样生成的程序；每次实际绑定参数并执行全部模型运算。
`H3_KERNEL_PROGRAM_CACHE` 指定生成程序目录，`H3_KERNEL_FACTORY_REPORT` 指定命中报告。
实际缓存入口已在两个全新四卡进程完成完整生成，使用干净 r8 数学和窄头 RMS：197 个唯一配方一致，第二进程 209 次调用全部命中。
两次对本地参考 SSIM 为 96.65938% / 96.65605%，重复 SSIM 99.49097%。不将跨进程首轮差值当作稳态加速。
证据见 `benchmarks/cached-entry-full-validation-20261127.json`；后续输入时长提前校验不改变数学执行类。

## 证据与实现边界

| 材料 | 内容 |
|---|---|
| `docs/技术报告.md` | 方法、完整性能/质量结果、资源范围及未采用方案 |
| `docs/算子边界审计.md` | 模型数学、宿主辅助和实际执行记录的覆盖范围 |
| `docs/答辩说明.md` | 现场说明与证据索引 |
| `benchmarks/final-release-validation-20261127.json` | r9 干净重建与五用例实际生成的完成记录 |
| `docs/恢复与优化记录.md` | 恢复过程、失败诊断和实验记录 |
| `benchmarks/` | 已完成实验的固定机器可读报告 |
| `THIRD_PARTY_NOTICES.txt` | 依赖来源、算法参考及许可证 |

新增设备数学均用九齿表达，没有直接手写 Triton/CUDA 内核，也没有在九齿内部调用第三方现成计算内核。
完整候选的 Python 数值记录覆盖 1067 种签名，无记录遗漏；该追踪不覆盖原生 Core 内部或直接设备启动，不能代替源码审查。
神经网络视频/音频解码属于模型计算，已迁移到九齿；宿主分词、原始随机输入、文件读写和媒体封装单独声明。

资源数字按实际实验范围说明：流式 VAE 的约 1.43 GiB 节省是固定基线下的单卡组件结果，不能当作完整八卡系统峰值下降。
完整系统采用驱动采样，可能漏过瞬时峰值；权重常驻、加载、冷编译、预热和稳态不混计。

`scripts/export_run_evidence.py` 导出已完成会话的视频、原报告、比较结果和日志；
`scripts/aggregate_evidence.py` 逐项验哈希并保留原始导出，汇总多轮证据；
`scripts/assemble_release.py` 打包已提交源码、固定离线依赖和经过验证的证据。
Git bundle 是额外防丢备份，不能代替干净重建和完整生成验收。

最终源码离线包为 `/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/runtime/releases/h3-submission-20261127-final.tar.gz`，
同目录的 `.tar.gz.json` 记录包哈希、源码提交和清单；`h3-submission-20261127-final.bundle` 保存完整工程 Git 历史。
包内 `evidence/manifest.json` 覆盖十组已完成的生成证据和额外原始记录。模型权重由统一模型目录提供，包内不重复携带。
