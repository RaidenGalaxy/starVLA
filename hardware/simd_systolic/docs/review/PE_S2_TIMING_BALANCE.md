# TSMC N7 PE 的 S2 时序平衡

基线为移除 INT64 算术后的两级共享 F2。组合候选保留 E1、E2 捕获与 E3 上下文写回。第一个候选把正反两个块级首位搜索移到方向选择之前，第二个候选在此基础上并行计算 S1 块传播位，第三个候选再提前译码写回状态。每个候选和基线都以独立源码清单及同一 1 ns N7 约束建立比较。 [组合候选微架构图](../../artifacts/shared_arithmetic/s2_timing_balance/deliverables/pe_microarchitecture_shared.pdf)

## 布局前对照

| 版本 | 单元面积，µm² | ssn40 S1 setup，ps | ssn40 S2 FP setup，ps | ssn40 写回 setup，ps | ssn40 状态端口 setup，ps |
|---|---:|---:|---:|---:|---:|
| 基线 | 14,379.55 | −414.9 | −484.9 | +209.1 | +418.7 |
| 并行首位搜索 | 14,357.86 | −414.8 | −497.1 | +207.2 | +418.7 |
| 加并行传播位 | 14,418.54 | −423.9 | −492.9 | +207.2 | +418.7 |
| 加状态预解码 | 14,432.11 | −413.7 | −493.5 | +249.5 | +703.7 |
| E2 重切分 | 14,846.97 | −422.1 | −67.1 | −497.0 | −402.6 |
| E2 规格化控制前置 | 14,506.57 | −418.4 | −446.8 | −480.0 | −405.6 |

表中 S1 取共享与 FP 元数据组的较差裕量，写回取 E2 寄存器到上下文状态寄存器。三套组合候选均通过 RTL 到映射网表等价。并行首位搜索使慢角最差路径上的前导零信号约从 628 ps 提前到 469–479 ps，同时临界终点转到 lane 8 或 9 指数位。最终到达裕量仍低于基线。状态预解码改善了端口与写回预算，落在 S2 的慢角最差路径仍需处理。 [八角对照](../../artifacts/shared_arithmetic/s2_timing_balance/prelayout_comparison.json) · [组合入围版慢角 S2 路径](../../artifacts/shared_arithmetic/s2_timing_balance/parallel_propagate/prelayout/sta/ssn40/S2_fp.rpt)

组合入围版在 ssn40 和 ss0 的 S2 FP 落后 S1 约 68.9 和 59.8 ps，超过预定的 50 ps 门槛。独立 streaming PE 原型改为在 E2 捕获幅值、首位、指数、符号、sticky 与特殊值元数据，规格化和舍入在 E2→E3 完成。该候选从含状态预解码的组合版本派生，以利用写回段的控制优化。它保留 E3 的状态写回边沿，使用原两级 `valid` 与四拍反馈调度。这个分界借鉴 Ten-Four 将累加和浮点收尾放在相邻流水级的做法。 [E2 重切分原型图](../../artifacts/shared_arithmetic/s2_timing_balance/retimed/deliverables/pe_microarchitecture_shared.pdf) · [Ten-Four §III-B](https://arxiv.org/html/2512.00053v3)

第一次重切分将 ssn40 的 S2 FP 裕量改善到 −67.1 ps。E2→E3 的最差裕量降到 −497.0 ps，关键路径从捕获的首位信息经过移位量计算、宽尾数移位和舍入抵达上下文。整 PE 的八角最差 setup 较基线退化 12.0 ps，映射面积升至 14,846.97 µm²。随后实现了规格化控制前置原型，将移位量与规格化指数预计算放回 E1→E2，E2→E3 保留宽移位、局部指数修正及 RNE。两个原型均与组合版本共享相同的 Booth、CSA 和进位链。 [首次重切分八角数据](../../artifacts/shared_arithmetic/s2_timing_balance/retimed/prelayout_selection.json) · [控制前置 PE 图](../../artifacts/shared_arithmetic/s2_timing_balance/retimed_controls/deliverables/pe_microarchitecture_shared.pdf)

控制前置将 S1 与 S2 FP 的慢角裕量差收窄到 28.4 ps。整颗 PE 的最差路径仍是写回，从 E2 移位量寄存器经过宽尾数移位和舍入抵达上下文。全局最差 setup 较基线改善 4.9 ps，最差 hold 为 −28.7 ps。映射面积较基线增加 0.88%，E2 浮点寄存器位数为 1,972，较首次重切分少 260 位。控制前置按预定排序进入同口径的 ICC2 和完整 8×8 综合。 [控制前置八角对照](../../artifacts/shared_arithmetic/s2_timing_balance/retimed_controls/prelayout_selection.json) · [慢角写回路径](../../artifacts/shared_arithmetic/s2_timing_balance/retimed_controls/prelayout/sta/ssn40/E2_writeback.rpt)

另按 E1 算术寄存器到 E2 寄存器约束 launch/capture。基线 ssn40 的 S2 整数路径和浮点路径分别为 +373.4 ps 和 −484.9 ps。首次重切分 E2 浮点捕获端点的 −67.1 ps 最差路径从输入 `io_in_valid` 发起，同级寄存器间的浮点算术路径为 −48.1 ps。 [基线 E1→E2 记录](../../artifacts/shared_arithmetic/s2_timing_balance/baseline/s2_datapath/summary.json) · [重切分 E1→E2 记录](../../artifacts/shared_arithmetic/s2_timing_balance/retimed/s2_datapath/summary.json)

## 功能与时序仿真

两种传播和首位实现通过 81 位预译码、77 位预译码和 77 位并行局部候选三种配置的 Formality 对照。并行传播位入围版对基线的整 PE 源 RTL Formality 有 14,161 个通过的比较点。两个重切分原型通过各自 RTL 到映射网表的比较，作为独立计算核时，两种指数宽度的规格化和舍入也通过了局部 Formality 对照。状态预解码候选通过 78,300 条独立参考 ALU 向量及 2,992 条浮点定向向量。状态预解码候选对基线的整 PE 源 RTL Formality 对照仍有未通过项，包括状态输出和上下文寄存器。 [累加器等价记录](../../artifacts/shared_arithmetic/s2_timing_balance/functional/accumulator_equivalence/) · [并行传播位整 PE 等价](../../artifacts/shared_arithmetic/s2_timing_balance/functional/parallel_propagate_rtl_equivalence/equivalence.log) · [状态预解码首次对照](../../artifacts/shared_arithmetic/s2_timing_balance/functional/streaming_rtl_equivalence/equivalence.json) · [控制前置局部等价](../../artifacts/shared_arithmetic/s2_timing_balance/functional/temporal/retimed_controls_normalization/verify.log) · [浮点定向证据](../../artifacts/shared_arithmetic/s2_timing_balance/functional/fp_boundaries/verification.json)

并行传播位、首次重切分和控制前置三个 PEcycle 回放在 tt25 与 ffn40 均匹配 194/194 笔。ssn40 依次匹配 68、76 和 94 笔，共 194 笔。三个页面均在 Firefox 通过 27 个双笔视图及双向高亮测试。两套重切分原型各通过 8×8 的 27,675 个独立周期模型观测点，覆盖所有算术格式及 16 个上下文。三个版本的 19 组 8×8 VCS 和 DRAMSim3 回放均与基线的输出和计数一致。 [组合入围版 PEcycle](../../artifacts/shared_arithmetic/s2_timing_balance/parallel_propagate/pe_cycle/deliverables/index.html) · [首次重切分 PEcycle](../../artifacts/shared_arithmetic/s2_timing_balance/retimed/pe_cycle/deliverables/index.html) · [控制前置 PEcycle](../../artifacts/shared_arithmetic/s2_timing_balance/retimed_controls/pe_cycle/deliverables/index.html) · [控制前置逐周期记录](../../artifacts/shared_arithmetic/s2_timing_balance/retimed_controls/functional/events8.log) · [控制前置 19 组负载](../../artifacts/shared_arithmetic/s2_timing_balance/retimed_controls/workloads/workloads.json)

## 物理验证口径

基线沿用已完成的 N7 CTS 与最终详细布线。其 RTL、物理脚本、约束策略和工具库与本轮匹配。基线最终布线有 275 项 DRC，其八角 RC 提取只用于诊断。在 ssn40，最终布线全局 setup 为 −90.1 ps，由状态输出端口限制。S1 共享和 S2 FP 分别为 −78.1 ps 和 −83.7 ps，S2 整数为 +242.6 ps。组合入围版重新布线和综合完整 8×8 GEMM，正式签核以几何审计、正式提取和全部 PVT 的 setup/hold 结果为准。默认 RTL 在对照期间使用源码已核对的移除 INT64 后基线。 [基线最终布线证据](../../artifacts/shared_arithmetic/int64_core_removal/final_route_diagnostics.json) · [八角提取路径组](../../artifacts/shared_arithmetic/s2_timing_balance/baseline/extracted_stages/summary.json) · [后端运行状态](../../artifacts/shared_arithmetic/s2_timing_balance/backend_status.json)
