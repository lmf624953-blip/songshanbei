# MiniMax-H3 FL2VA：海光八卡恢复与优化

工程恢复自 `h3_adaptation_bundle.tar.gz`。目标平台为 BW/gfx936、8×64 GiB、DTK 26.04。
赛题以本目录的 PDF 为当前依据：仅 FL2VA，评分权重为规格 20%、相似度 30%、性能资源 30%、工程质量 20%。

## 当前状态

- 归档文件 SHA256、六个上游源码版本及模型 63 个文件内容哈希已验证。
- SLURM 作业 1218429 已确认八张 BW/gfx936，每卡 65520 MiB。
- 独立运行环境、原生框架与桥接已重建，八卡注意力数值检查通过，公开样例完整生成和抽样画面复核通过。
- 首轮完整部署和本地独立质量参考均完成；常驻连续三用例回归通过。
- 阶段进展见 `docs/恢复与优化记录.md`，机器可读状态见 `artifacts/recovery-status.json`。
- 八卡注意力完整预热后 A/B/A/B 成功，请求中位数 651.126 → 620.357 秒，耗时降低 4.73%；此轮 VAE 保持恢复版。
- RoPE、Euler、视频/音频 VAE、视觉像素缩放及流式输出均有九齿组合路径。四卡两次完整规格通过，预热后请求约 993.970 秒；不能作为同资源八卡加速证据。
- 完整执行记录覆盖 1067 种签名，没有记录遗漏；观测范围与宿主辅助声明见 `docs/算子边界审计.md`。
- 注意力与调制融合八卡配对补跑成功：请求中位数 636.943 → 503.801 秒，耗时降低 20.90%；此轮 VAE/辅助算术保持恢复版。
- 完整九齿组合八卡配对成功：请求中位数 636.303 → 504.144 秒，耗时降低 20.77%；此轮头 RMS 保持原版。
- r7 干净包离线重建后，实际优化 CLI 的公开/768²/公开三次完整请求通过，无源码覆盖；公开规格预热后请求 507.053 秒。
- 固定检查包在全新目录无覆盖文件离线重建后，CPU 构建、模型哈希、预处理及一卡设备检查通过，见 `benchmarks/offline-checkpoint-rebuild-20261126.json`。

完整方法、性能证据与当前限制见 `docs/技术报告.md`。所有相似度均为本地独立参考比较，不代表赛方验收。

## 完整优化候选入口

重建匹配的 Core/LM 后，可在已分配的设备环境执行：

```bash
source scripts/activate.sh
python scripts/h3_optimized.py batch \
  --model-path=/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3 \
  --cases=samples/session_regression/cases.json \
  --output-dir=outputs/optimized_manual
```

该入口组合完整九齿 VAE/辅助算术、视觉缩放、流式时间块、调制融合及注意力候选，兼容 `h3_infer.py` 的
`fl2va` / `batch` 参数。首次启动准备独立运行时，后续逐次核验源文件和补丁哈希；稳定命名用于复用编译产物。
生成结果仍逐次完整计算。`--help` 和 `--check-inputs` 可做宿主参数检查。
当前集成回归正在执行，尚不将此入口标记为最终提交验收版；主目录旧原生库须先重建匹配融合接口。

新增可选 `--normalization-policy=ninetoothed-narrow`，通过宿主桥接替换足够大的 BF16 128 维头 RMS，
支持原始打包 QKV 视图；`restored` 会恢复 Core 原始调度器。普通入口默认 `restored`，主目录新一轮优化候选默认开启该项。
新入口的单卡数值和恢复检查通过，正在独立完整生成验证中；当前冻结 r7 包不包含这项后续修改。
新的 `scripts/run_final_candidate.sbatch` 将在干净重建后执行真实 CLI 的三种画布请求，再完成完整预热和 A/B/A/B 性能配对。

## 路径与恢复

`env/machine.local.sh` 定义工具链和持久存储；权重和原始源码保留在存储目录。
本项目使用独立 `.venv`，其 Python 3.11.17 基础解释器位于存储下的 `runtime/python311`。

```bash
cd /public/home/zhanghengyu2/songshan
bash scripts/restore_dependencies.sh
bash scripts/restore_xmake.sh
bash scripts/build_frameworks.sh --check
bash scripts/build_frameworks.sh
```

模型迁移后须重新校验内容并绑定路径：

```bash
python scripts/verify_local_model.py /work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3
```

## 八卡完整验证

```bash
sbatch scripts/run_baseline.sbatch
```

日志保存在 `logs/baseline-<job_id>.log`，生成日志、配置和视频保存在
`outputs/public_fl2va/<timestamp>_<pid>_infinilm/`。
该入口固定公开回归样例的 124 帧、50 步、seed 42、24 FPS；正式评测应遵循出题方指定参数。
50 个 sigma 节点在当前调度器中对应 49 次主干预测。

交互计算会话中也可执行：

```bash
source scripts/activate.sh
python scripts/prepare_public_sample.py --check
python -u scripts/run_public_fl2va.py
python scripts/validate_public_output.py outputs/public_fl2va/<实际运行目录>
```

成功退出及媒体规格通过后，还须检查画面并与相同输入、配置的参考输出比较。
公开首帧输入的 SSIM、历史生成耗时及组件数值测试均不能替代正式参考相似度。

已验证的首轮视频：`outputs/public_fl2va/20261126_102426_3867553_infinilm/video.mp4`。
验证记录与分段耗时见 `benchmarks/restored-baseline-20261126.json`。

## 本地独立质量参考

当前 Python 3.11 厂商栈缺少匹配的 FlashAttention 包。参考启动器使用 PyTorch MATH SDPA，
按查询行分块，保留每个查询的全部键值和相同模型、帧数、步数、种子。
原始上游入口与比较脚本保留在存储的原始源码中，未修改。

```bash
sbatch scripts/check_reference_math.sbatch
sbatch --export=ALL,H3_BACKEND=legacy,H3_REFERENCE_MODE=math --time=12:00:00 scripts/run_baseline.sbatch
```

该参考用于本地数值和视频相似度对照；其运行成本单独记录。
优化加速比使用相同资源和计时方式下的原生候选配对运行计算。
参考视频生成后，可使用原始 `InfiniLM/examples/minimax_h3_compare.py` 的
`--tasks=fl2va --reference-fl2va-video=... --infinilm-fl2va-video=...` 比较已有输出。

## 恢复原则

原始权重与源码保留；上游补丁应用到 `sources/*-build` 副本。
先完整生成与正确性验收，再按实测瓶颈优化，并保留每次实验的配置、质量、耗时与资源记录。

## 连续用例与优化实验

在已经申请的八卡计算会话中，可保持权重常驻，逐个重新执行完整请求：

```bash
python scripts/h3_infer.py batch \
  --model-path=/work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3 \
  --cases=samples/session_regression/cases.json \
  --output-dir=outputs/session_manual
```

JSON 数组或 JSON Lines 中每条请求支持 `text`、`first_frame`、`last_frame`、`num_frames`、`steps`、`seed`、`height`、`width`、`output`。
图片相对路径以用例文件所在目录为基准；不同请求的输出不能重名。
`--check-inputs` 仅做宿主输入检查。正式工作量以评测规定参数为准，示例中的不同画布仅用于连续运行稳定性回归。

实验性 `--attention-policy=score-fp32-kpack2` 只替换大序列、非因果、128 维等头数注意力，其余路径保留恢复内核。
`--auxiliary-math-policy=ninetoothed-aux` 替换三轴 RoPE 缓存及确定性 Euler 更新；不支持随机重采样调度，不自动回退其他数值实现。
两类候选须完成完整视频对照后再决定默认策略。

独立构建中还提供 `--attention-policy=score-fp32-kpack2-causal` 以及
`--modulation-policy=ninetoothed-fused`：前者增加单 KV 头因果注意力的精确可见范围和查询头调度优化；
后者通过 Core/LM 的新宿主接口运行 NineToothed RMS/AdaLN 和门控残差，避免展开完整逐 token 调制张量。
融合路径须重建匹配的 Core/LM 与宿主桥接；当前主目录原生库保持恢复版本，直接启用会明确拒绝。
两者已通过设备数值检查及完整预热后的 A/B/A/B 交替生成，见 `benchmarks/fused-paired-full-generation-20261126.json`。

`scripts/run_paired_generation.sbatch` 运行两次完整预热和原版/候选交替四次完整请求，分别记录模型加载、稳态请求、配置、画面差异及每 2 秒的驱动层显存采样。
`scripts/run_auxiliary_regression.sbatch` 独立执行原版/辅助候选/原版三次完整请求，检查质量与状态恢复，不以该回归宣称加速。
批量入口首个请求记录注意力形状和 VAE 叶模块调用元数据，便于分析实际路径；这不等于完整算子审计。

`--vae-math-policy=ninetoothed-video-encoder` 显式开启视频编码器候选。它保留 FP32 及帧间独立的分组统计，
首帧因果卷积会消除与已知零填充相乘的滤波器平面；帧数、步数及模型参数不变。
当前默认仍为 `restored`；完整视频质量与剩余算子边界审计尚未完成，不能视为正式提交版本。

完整预热还会记录 Python 可见的 ATen 操作元数据，不记录张量数值。
交替性能作业默认关闭设备分析；可用 `H3_PROFILE_KERNELS=1` 显式开启预热中的主干预测分析。
简单设备自检通过，但首次完整八卡分析作业收到 SIGKILL，原因尚未确定。
补跑分别记录执行阶段、宿主进程与 cgroup 内存；计时请求不启用设备分析器。

视频 VAE 编解码、块混合、后验采样算术、音频解码和输入/输出仿射新增组合候选：
`--auxiliary-math-policy=ninetoothed-aux --vae-math-policy=ninetoothed-fl2va-vae`。
真实权重下的实际条件编码及视频/音频输出模块检查通过，记录见
`benchmarks/vae-decoder-validation-20261126.json`。输入噪声保留参考实现的宿主随机生成器、种子和抽样顺序。

`--vae-math-policy=ninetoothed-fl2va-vae-optimized` 进一步选择向量归一化、实际矩阵尺寸的投影分块及
64 维紧凑注意力、QKV 合并投影及投影/SwiGLU 融合，仍需同时指定 `--auxiliary-math-policy=ninetoothed-aux`。
实际解码几何与 FL2VA 输出块的组件数值验证已通过；完整 124 帧 A/B/A 作业为 `1225801`。
目前候选解码器组件仍慢于恢复版，尚无完整生成加速结论。
使用隔离调用缓存的最新组件约为 163 ms，恢复版约为 159 ms，证据见 `benchmarks/decoder-fusion-validation-20261126.json`。
完整 VAE 策略同时迁移视觉图像处理器的像素归一化；图像缩放及其他宿主路径仍在边界审计中。

宿主调用计划缓存保存在 `experiments/ninetoothed/`，没有改变默认九齿源码。
可执行 `python scripts/prepare_metadata_cache_experiment.py --destination=/新的实验目录`，
再将该目录的 `src` 加到 `PYTHONPATH` 前端复现。此缓存只保留可重绑的调用结构和标量元数据，
不保存生成激活或历史输出。验证与平台 AOT 限制见 `benchmarks/decoder-runtime-optimization-20261126.json`。
组合候选尚未完成完整视频验收；性能调优及剩余执行路径审计继续进行。

离线包生成、配置和重建入口分别为 `scripts/assemble_release.py`、`scripts/configure_release.py`、`scripts/rebuild_offline.sh`。
模型权重不重复打包。已补齐厂商 Torch 在构建时需要的系统 `gflags/glog` 头文件与许可，载荷哈希见 `env/native-build-headers.json`。

显式 `--vae-math-policy=ninetoothed-fl2va-vae-optimized-vision` 加入九齿图像缩放；仍需指定辅助策略。
9 组缩放及 3 组真实处理器组合检查中，像素和条件编码器输入逐元素一致。完整生成回归尚待完成。
时间块存储和运行时临时张量释放实验尚未改变默认实现，证据和测量限制见
`benchmarks/vision-storage-runtime-validation-20261126.json`。
生命周期补丁可用 `python scripts/prepare_metadata_cache_experiment.py --destination=/新目录 --lifetime-only`
独立重放；也可用 `--release-dry-run-tensors` 与现有元数据缓存实验组合。

`--vae-math-policy=ninetoothed-fl2va-vae-streaming` 同时开启优化解码、九齿视觉缩放和时间块输出搬运。
它在 GPU 完成所有神经网络计算、混合和像素变换，再同步搬到 CPU；没有缓存输出或减少生成工作。
真实 VAE 组件峰值约节省 1.43 GiB，完整系统回归仍待完成。证据见上述组件报告。

跨进程编译命名可通过 `scripts/with_stable_kernel_names.py` 显式启用，需使用包含可选命名补丁的九齿运行时。
它复用已验证实验的相同代码，只缓存编译工厂的形状/配置及生成代码；未缓存模型激活或视频结果。
完整模型中的冷启动收益尚待验证。
`prepare_metadata_cache_experiment.py` 的 `--compact-metadata-json` 选项重放紧凑调试信息补丁；
`--cache-index-parsing` 仍为实验选项。三组设备源码及调试信息等价性、43 项上游回归和设备组合检查通过，
证据见 `benchmarks/compiler-metadata-validation-20261126.json`。
