# TSMC N7 四级 streaming PE

以移除 INT64 后的 streaming PE 为对照。原版有 E1 和 E2 算术捕获，以及 E3 上下文写入。四级版在 E2 捕获精确幅值和首位信息，在 E3 捕获完整的 512 位结果与状态，E4 提交上下文。第四级由已寄存的独热地址驱动。同一 `ctx` 在 E1 接受，在 E4 写回，下一笔在 E5 使用新 C。同 `ctx` 的发射间隔仍为四拍。 [基线源码清单](../../artifacts/shared_arithmetic/int64_core_removal/candidate/cohort.json) · [四级 PE 图](../../artifacts/shared_arithmetic/pe_four_stage/four_stage/deliverables/pe_microarchitecture.pdf)

## RTL 配置和时序契约

流式候选由 `--streaming-pe-pipeline` 选择，适用于独立 streaming PE、mesh、TileSystem 和 GEMM。独立 PE 通过 `--streaming` 进入流式入口。默认配置是 `baseline`。原来的 `stages=2` 仍选择 F2 通用 ALU。四级 streaming 清单使用 `pe_pipeline_intervals=4`、`pe_accept_to_commit_cycles=3` 和 `feedback_issue_interval=4` 表达真实阵列流水。辅助与弹性通路继续使用 F2。

| 配置 | E1 共享捕获 | E2 浮点捕获 | E3、E4 |
|---|---|---|---|
| `four_stage` | 块内和、G/P、首位候选 | 幅值、前导零、指数及标志 | 规格化、RNE、打包后寄存，随后提交 |
| `four_stage_csa` | CSA 两行 | 同主方案 | 同主方案 |
| `four_stage_norm` | 同主方案 | 幅值、规格化移位量与指数、标志 | 宽尾数移位、RNE、打包后寄存，随后提交 |

保留九种计算格式、逐项 FP32 FMA 的精确舍入、16 个上下文和 INT/FP 共用的 Booth、CSA 和进位通路。写回仍包含 mask 关闭的原 C、sticky flags、初始化和 pending 状态。流水划分借鉴乘积、累计与规格化的分界，并为状态提交留出独立一级。 [Ten-Four Fig. 2](https://arxiv.org/pdf/2512.00053v3#page=3)

## 基线端点审计与功能验证

基线已按网表、向量和 VCD 的身份校验三组角落。典型角的 185 笔有效事务与 9 笔复位中止匹配代表性捕获边沿。对原始 VCD 复查了基线 8,460 条、入围版 11,093 条带端点的波形观察区间。缺失探针和无翻转信号分别标记。四级图单列实际 E3 结果寄存器时钟、E4 的代表性 D/Q 和 E4→E5 反馈。全 lane setup/hold 展开独立表格。 [基线端点审计](../../artifacts/shared_arithmetic/pe_four_stage/baseline/endpoint_audit.json) · [基线图的波形端点对照](../../artifacts/shared_arithmetic/pe_four_stage/baseline/plotted_endpoints.json) · [入围版图的波形端点对照](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/plotted_endpoints.json) · [入围版 PEcycle](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/pe_cycle/deliverables/index.html)

四级主方案通过 27,675 个 8×8 结果与周期观测、I32 的 65,536 次逐次相关累加，以及 E2、E3、E4 共 27 次复位中止。独立流式 PE 的 16 个上下文连续发射和提交均为每拍一笔。同一 `ctx` 四拍验证使用前一笔提交后的 C，三拍提前复用触发硬件断言。规格化分界和 CSA 分界通过局部 Formality，各候选的映射与回放记录保存在独立目录。 [主方案阵列事件](../../artifacts/shared_arithmetic/pe_four_stage/four_stage/functional/events.log) · [E4 及反馈的 RTL 波形](../../artifacts/shared_arithmetic/pe_four_stage/four_stage/functional/rtl_edges/verification.json) · [长 K](../../artifacts/shared_arithmetic/pe_four_stage/four_stage/functional/long_k65536.log)

主方案和入围版各通过 19 组 VCS/DRAMSim3 负载。输出、MAC、溢出、反馈停顿和逻辑读写计数与基线一致。测试中的 prefill 增加 256 个计算周期，尾块增加 9 个，单行 decode 的周期差为 0。各负载的差值都与独立排空模型一致。 [主方案负载](../../artifacts/shared_arithmetic/pe_four_stage/four_stage/workloads/workloads.json) · [入围版负载](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/workloads/workloads.json)

入围版的 `tt25` 和 `ffn40` 门级回放各匹配 212/212 笔。`ssn40` 匹配 86/212 笔。Firefox 通过了 27 组连续双笔以及 E2、E3、E4 复位中止、mask、四拍反馈与全 lane STA 展示检查。8×8 的 DMA 读入、核心执行和部分写回复位重启均通过，TileSystem 的辅助通路回归保持 F2 结果与反压语义。上下文选择从生成 RTL 提取，符号化全部 C、`initialized`、`ctx` 与 `clear`，512 个比较点全部通过。 [入围版门级回放](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/pe_cycle/deliverables/verification.json) · [GEMM 复位重启](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/functional/reset/verification.json) · [TileSystem 辅助路径](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/functional/auxiliary.log) · [上下文 C 读回等价](../../artifacts/shared_arithmetic/pe_four_stage/formal/context_read/verify.log)

## 1 ns 物理验证

下表为 1 ns、`ssn40` 的布局前 setup 裕量。三套四级方案的全局最差 setup 都出现在 S3 FP。

| 四级配置 | S1 共享 | S2 FP | S3 FP | S4 写回 | E4→E5 反馈 | PE 面积 |
|---|---:|---:|---:|---:|---:|---:|
| 主方案 | −417.4 ps | −211.9 ps | −490.6 ps | +146.1 ps | −335.4 ps | 14,368.86 µm² |
| CSA 两行提前捕获 | −432.5 ps | −290.0 ps | −498.2 ps | +152.0 ps | −335.2 ps | 14,438.12 µm² |
| 规格化控制前置 | −420.2 ps | −387.6 ps | −478.3 ps | +146.1 ps | −334.3 ps | 14,131.75 µm² |

规格化控制前置入围。整 PE 最差 setup 比原三段基线改善 6.6 ps，布局前最差 hold 为 −23.5 ps。S3 关键路径从 `alu/cores_0_1/finish_shift_reg_2_` 穿过宽尾数移位、舍入和打包，到达 `alu/e3Result_data_reg_30_`。反馈从 `initialized_0_reg` 到 S1 的局部传播位。S4 写回和外部 flags 端口的慢角裕量分别为 +146.1 ps 和 +793.4 ps。 [候选八角排序](../../artifacts/shared_arithmetic/pe_four_stage/prelayout_selection.json) · [入围版慢角 S3 路径](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/prelayout/sta/ssn40/S3_fp.rpt) · [入围版反馈路径](../../artifacts/shared_arithmetic/pe_four_stage/four_stage_norm/prelayout/sta/ssn40/E4_feedback.rpt)

以全局最差 setup、setup TNS、PE 单元面积依次排序。入围方案按同一 N7 规则执行 ICC2、布线等价和八角提取时序，同时综合完整 8×8 GEMM。正式 1 GHz 通过要求几何和连通性通过，setup 和 hold 的 WNS ≥ 0 且 TNS = 0，功能和四拍反馈通过。 [后端运行状态](../../artifacts/shared_arithmetic/pe_four_stage/backend_status.json)
