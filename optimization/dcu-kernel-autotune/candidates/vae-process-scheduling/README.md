# VAE 多进程时间窗分派实验

对照现用两卡 Python 线程调度与按设备运行的独立进程，检查主机发射是否限制更多设备处理原独立时间窗。每个进程加载同一 VAE 权重，执行原 `_decode_clip`，不更改网络、batch、时空 tile 或注意力表达。父进程继续调用原 `decode_parallel` 的 padding、窗口顺序、重叠混合与最终裁剪。

当前入口使用官方 A 尺寸的固定种子诊断 latent，输出要求 `[1, 3, 124, 928, 768]`、有限且与现用两卡结果逐位一致。输入经过 CPU 共享存储交给子进程，子进程返回当前请求的完整窗口结果，父进程搬回主设备后执行原拼接。正式配对计时包含每请求的输入输出搬运、共享存储准备、解码、同步和拼接，工作进程的模型创建与预热单独记录。

~~~bash
project=/public/home/acvduipmem/xsh/songshanbei
code="$project/submission-xsh"
export IFAB_AFS_HOME="$code/runtime" H3_AUTOTUNE_CODE_ROOT="$code"
source "$IFAB_AFS_HOME/scripts/unified_dog_env.sh"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4
export H3_PY_ATTENTION_FP32_SCALE=1
unset H3_BENCH_JIT_CACHE H3_VAE_CACHE_REPLICAS
candidate="$code/optimization/dcu-kernel-autotune/candidates/vae-process-scheduling"
out=$(mktemp -d "$project/optimization/dcu-kernel-autotune/validation/vae-process-XXXXXXXX")
python -u "$candidate/bench.py" \
    /work1/share/sugonhpcapp01/zhanghengyu/songshanbei/models/MiniMax-H3 \
    "$out/run" --workers 4 7 --pairs 3 > "$out/bench.log" 2>&1
~~~

`run/result.json` 保存完整预热、逐位检查、交替配对、子进程耗时和分配器峰值。首轮两卡进程用于区分进程机制本身的代价，随后使用正式配置的 FP32 缩放 attention，比较四、七进程。每侧先完成完整预热，再执行三组交替配对。输出未逐位一致的变体不进入性能比较。

独立诊断后已完成11次完整模型常驻配对、普通默认入口、多用例及进程生命周期验证。同节点原资格记录为118.966930→107.276659秒，下降9.826488%；11个成片与已验收结果逐字节一致。进一步52条原始解码数值检查及32次资源稳态通过，详见[完整模型报告](../../docs/VAE七进程完整模型-a02r3n04.md)。[有效独立时间线和15120条原生PMC](../../docs/VAE七进程独立时间线与原生PMC-a02r3n04.md)已补齐。新发布目录实际八次A和三组配对为119.038359→108.155262秒，下降9.142513%，中位数107.346880秒；全部样本保留。当前默认已选择 `vae-process-7-a02r3n04`，完整记录见[当前最优版本](../../../当前最优版本.md)。独立实验中的进程分配器数字不包含完整模型资源，不能直接作为赛事显存指标。

## 完整模型候选接入

`process_runtime.py` 使用独立 subprocess 入口。这样不会触发 Python spawn 对现有无 main guard 的模型启动器进行重放。CPU tensor 共享存储的认证信息通过单次文件描述符传递，不写入环境变量或命令行。`check-ipc.py` 用实际 worker 引导入口验证两进程、三次输入更新的 CPU 共享存储往返和正常退出，它不构成模型数值验证。

宿主给原 `decode_parallel` 函数绑定独立的 `schedule_clips`，其拼接字节码和计算保持原样。worker 调用同一 `_decode_clip`，按继承的 `H3_PY_ATTENTION_FP32_SCALE` 加载匹配九齿 attention。每请求释放不再需要的 GPU 输出引用，并在响应前执行 Python GC，开销计入完整请求。记录 GC 前后的当前显存，用于核查长时间常驻时的对象生命周期。

完整模型候选由 `H3_VAE_PROCESS_WORKERS=7` 与 `H3_VAE_PROCESS_LOG_DIR=绝对路径` 显式启用，沿用已验收 `candidate.env` 的其他配置。`run-sequence.py --vae-process-variants` 只切换 VAE 调度，固定 Transformer 为当前已验收组合。`qualify.sh` 检查 IPC 后，执行同实例 A×8/B/C/返回 A、独立参考比较及汇总，普通公开入口另行验证。现阶段不自动修改 `selected-best.env`。

初始独立微测没有显式配置 FP32 attention，作为调度诊断保存。第二轮对齐正式路径的四、七进程均完成全部逐位与配对检查，原始程序冻结在 `snapshots/a02r3n04/`。后续完整模型候选还包含 subprocess 引导与 GC，因此最终性能以完整模型配对为准。

首次CPU IPC预检的六次数据往返通过，但3秒退出等待导致进程被提前终止，预检判为失败。改为统一20秒退出期限后，六次检查和两进程正常退出均通过。原始失败日志保留在本地独立实验目录。[独立实测及资格范围](../../docs/VAE多进程时间窗-a02r3n04.md)

## 打包与实际发布目录回归

`package-release.sh` 从已验收的行分片归一化目录复制运行组件，复核已有完整生成、普通入口、32次资源稳定性、恢复时间线及独立PMC。所有记录中的SO/HSACO都核对复制前后SHA，执行源码保持资格版本；资格后的README说明变化单独记录。此过程不重编译设备镜像，不复制模型权重，不自动切换默认配置。

~~~bash
candidate="$repo/optimization/dcu-kernel-autotune/candidates/vae-process-scheduling"
bash "$candidate/package-release.sh" "$stable_release" "$qualified_experiment" "$new_release"
bash "$candidate/check-packaged.sh" "$new_release" "$model" "$new_regression"
~~~

新目录首先标记 `qualified=false`、`selected=false`。`check-packaged.sh` 在新路径实际导入运行组件并连续执行两次完整A，确认进程开关、完整计算、位模式成片和正常退出。两条记录用于发布路径回归，原有三组配对仍是正式收益依据；不将单个预热后样本当作新的配对成绩。

统一入口已接入 `h3-vae-process-v1`，新的实际运行资格仍须以运行记录为据：

~~~bash
bash "$repo/optimization/reproduce-public-a.sh" resident "$new_release" "$model" "$new_measurement"
bash "$repo/optimization/reproduce-public-a.sh" single "$new_release" "$model" "$new_single"
~~~

`resident` 完整执行8次A，只切换VAE调度，双方各一次预热后统计三组配对，读取 `benchmark.json` 的 `wall.candidate.mean`；协议为 `minimax-h3-public-a-vae-process-paired-v1`。实际命令和每条请求记录仍完整保存。`single` 单列新进程墙钟。`release_identity.py` 在运行前检查29项已记录二进制和8项执行源码；新测量在加载权重前执行 `check-imports.py` 与实际入口的CPU IPC预检。

新账号不需要原实验目录即可创建待验组合：`reproduce-public-a.sh build-vae SHARDED_RELEASE NEW_RELEASE`。两参数模式调用 `bootstrap-release.sh`，复制重建组件、启用七进程，保留 `qualified=false`；不复制原有视频、计时或资格。三参数模式可复核已有完整实验。完整从源码重建与各计时字段集中维护在当前最优版本说明。

`finalize-release.py` 在完整测量成功且超过3%门槛后核对原普通入口、多用例、数值、资源、独立诊断、实际源码与设备身份，才能更新选版。原始测前JSON的 `full_release_qualified=false` 保留其历史含义；当前发布以 `release.json` 及 `selection.json` 为准。

归档诊断脚本曾命名为 `profile.py`，导致新worker中 `cProfile` 导入时遮蔽标准库，引发Diffusers循环导入。发布目录首次两请求回归在完成49次去噪后因此失败，没有成片或新成绩；父进程等待已失败的worker连接时由任务主动结束，记录退出143。现更名为 `profile-vae.py`，原诊断内容不变，原始trace/PMC实际运行的 `profile-driver.py` 不受影响。新增独立导入检查确认标准库模块路径、真实worker与VAE类导入，且不初始化GPU或加载权重；隔离的同名模块负例会在加载权重前被拒绝。保留此失败与修复证据，避免仅验证语法而遗漏新进程导入链。
