# P矩阵LDS读取与生产者重布局

本目录保留九齿长注意力编译后端的一轮负收益实验，没有接入模型。固定正式 packed 镜像为 `a00cc85245e936216531503c3c1dfb57293d00d907dd517b4b1b6c8932f8a3cd`。

`solve-layout.py` 使用已有真实设备的 `ds_read_m32x16_b16` / `_alt` 地址标签，求两次矩阵读取所需的P生产者重布局。有限144种词排列的地址约束均可解，维持4096个BF16值、8KiB P空间且无别名。它只说明捕获模型下的地址可行，不代表144种实现都已经在设备计时。

本轮选择一个normal指令布局。`build.py` 修改冻结九齿汇编的P生产者地址和full-block P读取：16条原BF16写入保留，只需一个生产者基址；四次普通64位读取改为两次矩阵读取。原FP32/BF16算术、128条MMAC及其顺序、八处barrier和尾部代码保持不变；P寄存器值只作同值重命名。默认只输出待编译源码，`--compile` 才生成候选镜像。未经数值资格不得接入模型。

`pilot.py` 在4097和27570两个真实packed长度验证原始输出BF16位模式、有限性和末尾guard，再在每个长度执行19对无profiler交替计时，包含每次V预排布。两项初筛均逐位一致，27570的正式参考/候选中位数为19.184637/19.308958ms，逐对耗时减少中位数为 **−0.643725%**。4097也没有可靠收益。数值覆盖只是初筛，没有扩大到完整95项边界与真实模型资格。

`profile-kernel.py` 在另一独立进程先预热，再通过 `hipprof --pmc --pmc-off --kernel-name dense_attention_aot_kernel --devices 0` 采集三对六条原生记录，顺序为reference/candidate/candidate/reference/reference/candidate。输出逐位一致，实际资源均为220 VGPR、64 SGPR、16KiB LDS和0 scratch。原生 `shared memory bank conflict` 从参考约0.0213%升到候选约10.94%，支持重布局引入新的bank压力这一解释；不能仅以读取指令减少判断性能。

结论是保留现用P布局。下一步如继续矩阵读取，应先检查producer的bank分布及原生alt指令布局，按完整请求3%预算决定优先级。没有证明所有重布局都无收益。

完整来源、CPU布局、原始样本及取舍见[JSON](../../docs/attention-p-matrix-a02r3n04.json)，原工具字段与数值见[原生PMC TXT](../../docs/attention-p-matrix-a02r3n04-pmc.txt)。模型权重、官方输入和默认发布均未改动。
