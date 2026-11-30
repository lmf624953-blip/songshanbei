# wzx-opt · 93.707 秒历史版本

这里记录原 93.707 秒测量与共享构建产物。当前分支的启动器默认运行 84 秒配置。请按 [84.581 秒复现说明](复现-84.581秒.md) 使用当前入口，复测历史配置时检出 `adecd740`。

InfiniFabric 八张 BW1000 上使用公开 A 和常驻模型测量。首轮预热 **175.901 秒**，正式三轮 **94.121 / 94.251 / 92.748 秒**，均值 **93.707 秒**。完成 MP4 写出后停止计时。四轮成片规格和音频长度均通过，与独立参考成片的 SSIM 均为 **96.476%**。[计时](evidence/public-a-timing.json) · [成片对照](evidence/public-a-quality.json) · [源码与构建清单](evidence/verified-source.json)

该运行使用 `dde13bfdba9a3b8073b2d94f72e3881f99b1c622` 的公开 A 常驻入口、八卡序列并行、四卡条件编码和四卡 VAE。长注意力使用九齿生成的 gfx936 镜像，优化包括 K/V 预取、片上概率布局、成对 FP32 加法，以及最大值未变化时跳过部分归约和缩放。InfiniLM 侧包含 QKV/输出分片交换、投影权重预转置和宽 SwiGLU。VAE 沿用原四卡调度。

## 复测

如果 Git LFS 下载旧版九齿文档 Logo 时返回 404，可用 `GIT_LFS_SKIP_SMUDGE=1` 检出分支。该文档图片不参与推理，下面的复测归档由普通 Git blob 保存。

在 InfiniFabric 独占八卡 Bash 中准备 Python 3.11、Torch 2.9.0 的海光构建、DTK 26.04 和 GCC 11.4，使用共享模型和比赛公开 A 原图。按仓库的安装说明构建个人运行环境，将其安装到当前工作树的 `runtime/`，或将 `runtime/` 链接到已准备好的个人目录。运行前确认 `runtime/unified-dog-input/first_frame.png` 与原模板一致。[运行环境安装](../../h3/README.md)

```bash
bash optimization/wzx-opt/run-public-a.sh \
  /public/home/aclsylqidf/shared/MiniMax-H3/diffusers \
  "$IFAB_AFS_HOME/wzx-opt-public-a-$(date +%Y%m%d-%H%M%S)"
```

脚本校验归档及原图哈希，在节点临时目录展开测量使用的镜像与库，再加载原八卡入口。缺少 InfiniCore Python 包时，会向个人运行环境补装归档中的版本。脚本还会在个人运行环境安装同一构建的注意力桥。输出目录须为新目录，结果包括 `timing.json`、`sequence/sequence-validation.json`、每轮 MP4 和原始阶段记录。可传入第三个参数指定另一份独立参考 MP4。

公开 A 为 `A dog falls asleep`、seed 42、50 步、124 帧、768 × 928、24 fps。每轮实际记录 49 次 Transformer 调用和 19,600 次长注意力回调。复测脚本使用一个模型进程完成 `A,A,A,A`，正式成绩只统计后三轮。

## 源码、产物与准备成本

- `source/attention/` 包含生成与后处理代码、官方构建使用的输入汇编，以及按实测变换重新生成的汇编。可用 `python optimization/wzx-opt/source/attention/rebuild-packed.py NEW_DIR` 在 CPU 上检查变换。在准备好的 DTK 环境中加 `--assemble` 可生成 gfx936 镜像。
- `source/native/` 包含基于仓库已适配的 InfiniLM 和 InfiniCore 源码的增量补丁及宽 SwiGLU 生成器。分别在对应框架目录用 `git apply --check` 检查并应用补丁，再沿用原框架的 Xmake 构建。InfiniCore 使用 gfx936、RCCL、ATen 和与 Torch 一致的 C++ ABI，InfiniLM 以相同 ABI 构建 `_infinilm`。
- `artifacts/` 固定保存官方实测使用的 AOT 文件、主机扩展、平台补充库及公开 A 参考成片。归档及构建清单中的 SHA-256 可用于检查复制后的文件。共享模型、安装缓存和虚拟环境继续由平台或用户提供。

长注意力的额外准备发生在构建阶段，包括对九齿生成汇编的变换和重新汇编。已验证的打包路径覆盖 4,096–65,536 token，并对布局和临时缓冲区作分派检查，其他情况由现有回退路径处理。归档解压、校验和构建在请求计时之前执行。模型首次请求的延迟单独记录。93.707 秒是归档中既有的官方实测，本分支整理后的启动入口尚未重新执行八卡推理。
