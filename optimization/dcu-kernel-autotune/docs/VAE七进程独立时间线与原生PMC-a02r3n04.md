# VAE七进程独立时间线与原生PMC

## 范围与结论

在 `a02r3n04` 对现用两卡线程、同七卡线程、七进程三条路径，分别采集完整VAE解码。采用正式 `H3_PY_ATTENTION_FP32_SCALE=1`、同一权重与原解码，固定诊断latent；全部预热和profiler排空单列。此诊断不包含Transformer，不是正式端到端性能测量。

独立trace和PMC两次进程均正常退出，三路完整原始输出逐位一致，七worker全部退出0，运行源码前后相同。两项诊断均核对三路各5040次 `h3_fp32_scale_kernel`，七进程每worker/设备各720次。

九齿VAE attention本身的执行时间基本相同，原生资源完全相同。七进程的收益主要来自原窗口的并行调度；这与已有无profiler完整请求118.966930→107.276659秒的配对结果相符，不将PMC或trace的耗时作为正式成绩。后续主要性能预算仍在约97.2秒的Transformer阶段。

## 时间线恢复与核对

原生hipprof JSON导出曾报告 `invalid_argument / stoull`，但原数据库 `pragma quick_check` 为 `ok`。新增[只读导出器](../candidates/vae-process-scheduling/analyze-trace.py)从原生 `HIPOPS` / `HIPCOPY` 与 `STR_TABLE` 生成Chrome `traceEvents`。只导出GPU kernel、设备copy及宿主ROI，未声称恢复所有HIP API调用。

- 共671811个kernel，精确匹配原 `TRACE_COUNTER` 的GPU事件计数；15120个attention，全部位于三路同步ROI内，没有丢弃ROI外的kernel。
- 主进程与七子进程按PID和设备交叉核对，避免把子进程kernel遗漏为虚假空泡。
- 数据库 `BeginNs/EndNs` 已是epoch ns。先减共同起点再换算微秒，没有再次叠加 `CONFIG` 的时间偏移。
- 输出完整GPU时间线约9.8MB gzip；attention重点时间线约2.4MB，已检查JSON结构、元数据、正时长及15120事件。未在浏览器界面人工验收渲染。

| 路径 | 各卡kernel区间覆盖率 | 各卡attention总和的平均值 |
| --- | --- | ---: |
| 两卡线程 | 卡0 79.68%，卡1 59.87% | 非均分：卡0四窗口、卡1三窗口 |
| 七卡线程 | 21.15%～21.22% | 约0.8846 s |
| 七进程 | 80.89%～81.07% | 约0.8838 s |

覆盖率只表示kernel区间并集占本次VAE ROI的比例，不是CU占用率、设备整体利用率或硬件PMC。copy、宿主准备、GC、窗口汇集和拼接均不计入kernel busy。七进程卡1～6最大的kernel内部间隙约0.97～1.40ms；各卡约0.65～0.68秒的尾部还包含原始输出回传与宿主工作。卡0还包括父进程的后处理kernel，所以其约0.664秒内部间隔跨越worker结束与父进程后处理，不能直接解释成worker内部供数停顿。

三路每次attention执行时间约1.23ms、总调用量相同。由此得到的执行时间线解释支持调度收益，但不唯一识别GIL、宿主锁或其他单一原因。kernel名称的卷积/GEMM/elementwise分类是启发式，卷积可能由GEMM实现，不用它冒充模型算子占比。

## 原生PMC字段

独立命令为 `hipprof --pmc --pmc-off --kernel-name h3_fp32_scale_kernel --devices 0,1,2,3,4,5,6 --follow-fork`，程序显式对父进程及各worker开启/停止采集。原生TXT共15120条记录，未改写任何字段或数值：[完整TXT](vae-process-model-a02r3n04-pmc.txt)。[汇总程序](../candidates/vae-process-scheduling/summarize-pmc.py)按父进程有序dispatch index区分两次父进程ROI，七子进程归入process，再以逐卡2880/2160及每卡720次等数量检查分组。

三路所有记录的资源一致：`grid size=237568`、`work group size=256`、`shared memory size=16384`、`scratch size=0`、`vgpr count=184`、`sgpr count=112`。

下表是各路5040条原生字段的算术均值，完整分布见[JSON](vae-process-model-a02r3n04-pmc.json)。

| 默认TXT字段 | 两卡线程 | 七卡线程 | 七进程 |
| --- | ---: | ---: | ---: |
| `kernel time` | 约0.001228 s | 约0.001228 s | 约0.001227 s |
| `processed ALU instructions` | 48.947553% | 48.909051% | 48.934445% |
| `performance` | 6349.750654 Gflops | 6347.547022 Gflops | 6355.639168 Gflops |
| `shared memory operation` | 13778944 | 13778944 | 13778944 |
| `shared memory bank conflict` | 50.945485% | 50.905411% | 50.931842% |
| `L1 cache unit is active` | 21.530034% | 21.526829% | 21.355151% |
| `L1 cache unit is stalled` | 0.272069% | 0.271415% | 0.266200% |
| `L2 cache write unit is stalled` | 0.031795% | 0.023230% | 0.078903% |
| `L2 cache hit rate` | 94.467247% | 94.468616% | 94.350534% |

`L1 cache unit is active`不是L1命中率，默认TXT没有L1 hit rate。bank conflict百分比也不等于端到端可削减的时间比例。这是VAE的九齿attention，不能与Transformer长注意力的PMC混用。

## 优先级与资源取舍

七进程每卡attention kernel时间总和约0.884秒。即使假想把它全部消除，按107.276659秒完整请求估算，也仅约0.82%的时间预算；此处只是理想上界预算，不是可达到的实测收益。因此本轮不因bank conflict约51%而优先重写该VAE attention，低于3%的方向先归档。

整个视频VAE约3.798秒，后续再节省3%的完整请求需要减少约3.218秒，要求视频VAE阶段再下降约85%。目前的有证据优先级是先完成七进程方案的发布整合，再针对Transformer现存注意力/GEMM及实际依赖供数瓶颈研究；复用已有GEMM全目录和长注意力负收益记录，避免重复有限参数扫表。VAE更小的IPC/GC或kernel改进先记录预算。

七进程增加权重副本、进程初始化和显存，已有普通入口与多用例资源记录继续有效。本轮采集没有修改解码数学实现或启用编译缓存优化。

## 复现与原始材料

按运行skill准备统一环境、独占八卡，显式设置 `H3_AUTOTUNE_CODE_ROOT` 和 `H3_PY_ATTENTION_FP32_SCALE=1`。调用[冻结诊断程序](../candidates/vae-process-scheduling/profile-vae.py)，两次profiler应串行执行；输出目录均须是新目录。

~~~bash
candidate="$repo/optimization/dcu-kernel-autotune/candidates/vae-process-scheduling"
mkdir -- "$trace_out"
hipprof --hip-trace --group-stream --devices 0,1,2,3,4,5,6 \
    --flush-interval 100 --buffer-size 10000 --trace-off --output-type 0 \
    --follow-fork -o "$trace_out/hipprof" \
    python -u "$candidate/profile-vae.py" "$model" "$trace_out/capture.json" --side all
python "$candidate/analyze-trace.py" \
    "$trace_out/hipprof.db" "$trace_out/capture.json" "$trace_out/recovered"

mkdir -- "$pmc_out"
hipprof --pmc --pmc-off --kernel-name h3_fp32_scale_kernel \
    --devices 0,1,2,3,4,5,6 --follow-fork -o "$pmc_out/pmc" \
    python -u "$candidate/profile-vae.py" "$model" "$pmc_out/capture.json" --side all
~~~

本账号实验根目录为 `/public/home/acvduipmem/xsh/songshanbei/optimization/dcu-kernel-autotune/validation/vae-process-model-a02r3n04-s4xxWpv7`。`trace-all` 保存原数据库和失败导出，`trace-recovered-v2` 保存校验后的恢复产物，`pmc-all` 保存独立原生TXT与capture，`pmc-summary` 保存汇总。二进制数据库和大时间线留在本地，源码、完整原生PMC、capture与摘要随Git归档。所有SHA及事件交叉检查见[trace摘要](vae-process-model-a02r3n04-trace.json)和[PMC摘要](vae-process-model-a02r3n04-pmc.json)。

有效独立诊断已补齐。后续可重建发布、统一性能入口及实际八请求回归均完成，当前已默认选择 `vae-process-7-a02r3n04`，新目录三组均值108.155262秒；本报告中的profiler时间仍仅用于诊断。最终资料见[当前发布说明](../../当前最优版本.md)。
