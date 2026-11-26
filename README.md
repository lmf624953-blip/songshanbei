# MiniMax-H3 FL2VA：海光八卡恢复与优化

工程恢复自 `h3_adaptation_bundle.tar.gz`。目标平台为 BW/gfx936、8×64 GiB、DTK 26.04。
赛题以本目录的 PDF 为当前依据：仅 FL2VA，评分权重为规格 20%、相似度 30%、性能资源 30%、工程质量 20%。

## 当前状态

- 归档文件 SHA256、六个上游源码版本及模型 63 个文件内容哈希已验证。
- SLURM 作业 1218429 已确认八张 BW/gfx936，每卡 65520 MiB。
- 独立运行环境、原生框架与桥接已重建，八卡注意力数值检查通过；完整生成执行中，参考相似度尚未验收。
- 阶段进展见 `docs/恢复与优化记录.md`，机器可读状态见 `artifacts/recovery-status.json`。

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

## 恢复原则

原始权重与源码保留；上游补丁应用到 `sources/*-build` 副本。
先完整生成与正确性验收，再按实测瓶颈优化，并保留每次实验的配置、质量、耗时与资源记录。
