# MiniMax-H3 八卡优化版复现

主分支沿用 `h3/` 的框架源码、安装脚本和原 FL2VA 入口。优化入口位于 `h3/optimization/`。公开 A 的已归档结果来自八张 BW1000，固定版本正式三轮均值 **83.948 秒**，首次预热 **272.556 秒**。以下步骤用于在主分支产生新的运行结果。[固定版本实测和工程验收](https://github.com/lmf624953-blip/songshanbei/tree/wzx-opt-84s-acceptance/optimization/wzx-opt/evidence)

## 1. 从 main 检出并准备离线输入

在可联网的机器检出主分支，记录提交，并下载锁定的安装输入和发布产物。把 `work` 设置为个人可写目录。平台已备有同一批文件时可直接校验并复用。

```bash
GIT_LFS_SKIP_SMUDGE=1 git -c core.autocrlf=false clone --single-branch --branch main \
  https://github.com/lmf624953-blip/songshanbei.git
cd songshanbei
git rev-parse HEAD
work=/path/to/personal-workspace
cache="$work/inputs"
python3.11 h3/rebuild/download_inputs.py --destination "$cache"
python3.11 h3/optimization/fetch-assets.py artifacts "$work/optimized-artifacts"
```

出网受限节点可将 Git 工作树连同 `.git`、离线输入和发布产物分别上传到个人目录。保留 Git 检出的换行设置，LZ4 的少数项目文本按清单需要 CRLF。发布产物由固定提交提供，下载器固定每个文件的 SHA-256。共享模型目录由比赛提供。

## 2. 在八卡节点准备运行时

使用平台 CPython 3.11、海光 Torch 2.9.0、DTK 26.04、GCC 11.4，容器或作业应分配八张 BW1000。现有 `h3` 构建流程、依赖预检和受限节点准备方法继续适用。

```bash
export H3_RUNTIME_DIR="$work/runtime"
export H3_OPT_ARTIFACTS="$work/optimized-artifacts"
source /opt/dtk/env.sh
export DTK_ROOT=/opt/dtk SONGSHAN_GCC_ROOT=/usr
export LD_LIBRARY_PATH="/opt/dtk/dcc/gcvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3.11 h3/rebuild.py --phase prepare --destination "$H3_RUNTIME_DIR" --cache-root "$cache"
python3.11 h3/optimization/fetch-assets.py artifacts "$H3_OPT_ARTIFACTS" --verify
```

候选入口加载上一步的固定优化产物。完整基础框架从源码重建另见项目安装说明。遇到系统 `attr`、`h2`、`Python.h` 读取限制，或只为独立参考所用的 FlashAttention 解包遇到单文件上限时，按官方平台的个人运行时兼容步骤处理，然后核对候选依赖和八卡枚举。[基础安装](../README.md) · [官方节点兼容步骤](https://github.com/lmf624953-blip/songshanbei/blob/wzx-opt-84s-acceptance/optimization/wzx-opt/%E5%B9%B3%E5%8F%B0%E7%8E%AF%E5%A2%83%E5%87%86%E5%A4%87.md)

## 3. 运行与验收

```bash
model=/public/home/aclsylqidf/shared/MiniMax-H3/diffusers
out="$work/public-a-$(date +%Y%m%d-%H%M%S)"
bash h3/optimization/run-public-a.sh "$model" "$out"
test "$(cat "$out/exit-code")" = 0
cat "$out/timing.json" "$out/verification.json"
```

公开 A 使用官方首帧、`A dog falls asleep`、seed 42、50 steps、124 帧。一次预热后记录三次完整请求的墙钟时间，计时到 MP4 写出。每轮验收核对 49 次 Transformer、19,600 次长注意力回调、七个 VAE 子进程和音视频规格。`validation.log` 和 `sequence/sequence-validation.json` 记录独立参考比较；`timing.json` 记录正式均值。

可单独启用整卡显存采样，记录五秒采样中的观测峰值。方形与尾帧验收需要固定的参考数据。两类运行都应使用新的输出目录。

```bash
export H3_OPT_REFERENCES="$work/optimized-references"
python3.11 h3/optimization/fetch-assets.py references "$H3_OPT_REFERENCES"
H3_CAPTURE_VRAM=1 bash h3/optimization/run-public-a.sh --shape-regression \
  "$model" "$work/shape-regression-$(date +%Y%m%d-%H%M%S)"
```

结果目录保留源码和库清单、运行日志、显存采样以及每次新生成的成片。正式报告注明模型加载、首次编译、预热和采样设置。资源紧张时可用 `H3_VAE_MEDIA_THREADS=4` 对照，或用 `H3_VAE_DIRECT_RGB=0` 核对 PIL 交接。

## 4. 重建打包长注意力镜像

长注意力的九齿生成入口、LLVM 变换、主机桥、固定输入汇编和原生补丁均在 `main`。下列命令使用随源码固定的输入汇编，生成输出写到个人工作区。可直接在 CPU 上检查汇编变换。

```bash
python3.11 h3/optimization/source/attention/rebuild-packed.py \
  h3/optimization/source/attention/h3-native96-packed.amdgcn \
  "$work/rebuilt-assembly"
```

准备好 DTK 和个人 Python 环境后，加上 `--assemble` 可生成 gfx936 HSACO。发布版本在官方环境重建得到的镜像与发布二进制逐字节一致。打包路径针对受支持的张量布局及 4,096 至 65,536 token 使用，其他情况走原有后备路径。

```bash
PYTHONPATH="$PWD/h3${PYTHONPATH:+:$PYTHONPATH}" \
  "$H3_RUNTIME_DIR/.venv/bin/python" \
  h3/optimization/source/attention/rebuild-packed.py \
  h3/optimization/source/attention/h3-native96-packed.amdgcn \
  "$work/rebuilt-assembly" --assemble
```

`h3/optimization/adaln/build-attention-aot.py` 用九齿生成注意力设备代码，并编译对应主机桥。`source/attention/h3-build-nine-reduction.py` 增加 AMD LLVM 变换。`source/attention/h3-build-packed-value-host.py` 用原始和候选镜像目录组装使用九齿 V 打包核的主机桥。三个入口可通过 `--help` 查看参数。框架本身的构建流程见[基础安装](../README.md)，另有 `source/native/` 下的适配补丁及宽 SwiGLU 生成器。八卡性能入口依第 1 步校验发布产物，构建、环境准备、模型加载和首次预热分别记录。
