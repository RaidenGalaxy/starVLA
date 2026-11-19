# SIMD F2 源码审查与迁移证据

起点为 `515da9f09f38f4ff7a70c6dc8979ec9932d394b7`，本地分支为 `codex/tsmc7-migration`。本记录区分实际 F2 设计、历史实验和验证工具，不将源码清单或语法检查当作功能证明。

## 文件清单与设计边界

`python3 scripts/audit_source_manifest.py` 对整个 Git 可见子工程生成逐文件 SHA256、分类及 Python 语法检查清单，见 `source_inventory.json`。长任务的源码、测试桥和依赖身份另由冻结 cohort 与构建 capabilities 绑定。

| 范围 | 审查关注点与验证 |
|---|---|
| Architecture / Generate / 配置 | Chisel 与 Python 的组合身份、时钟、两级算术、16 上下文、128KiB SRAM、11 格式，以及包与模块编译顺序 |
| Arithmetic / F2 RTL / vendor | 有符号扩展、累加位宽、屏蔽通道、RNE、NaN/零/溢出、使能与元数据对齐；独立有理数参考、动态 F2 回放及导出补丁重生成 |
| Array / PE | 上下文依赖、初始化、提交、种子写入、独立上下文 II=1、反馈间隔、波前对齐与排空；数值、事件和独立周期模型回归 |
| System / FIFO / 仲裁 | 两时钟域、FIFO 双级同步、复位 epoch、读写仲裁、保留响应槽和反压；四态回归及首次竞争负向测试 |
| SRAM / 宏适配 | 地址与读写极性、固定控制、同步读、部分字节原子读改写、完成与物理流量计数、复位不清内容；真实宏模型与全地址检查 |
| DMA / GEMM | 读响应重排、credit、字节使能、K 分块、尾部、初始 C、分组量化、预取、输出转换、故障和中断重启 |
| C++ / DPI / Python | 时钟边沿与采样顺序、DRAMSim3 tCK、同周期握手、结果完整性、X/Z、重复及缺失结果、日志与二进制身份 |
| N7 物理入口 | 原始 PVT 与单位、真实 SRAM 数量、未映射逻辑与锁存器、黑盒逐个匹配、CDC 约束、寄生/时序覆盖及证据前置条件 |

`SimdFpHF.sv`、`SimdFpHF12.sv`、ASAP7 SRAM 和既有 Nangate/OpenROAD 物理实验不进入当前 N7 RTL/物理编译清单。历史物理脚本保留作参考；它们的历史报告不参与 N7 认证。历史文件的清单、入口及依赖分类不等于对其旧工艺签核结果重新认证。

## 已修复的问题

1. ALU 检查器去重 tag 后计数，可能漏过重复响应。现检查重复、缺失、越界、X/Z、数据、标志和周期，包含负向回放。
2. GEMM 结果检查现拒绝重复输出字节、重复完成及重复计数汇总；任何遗漏输出字节均失败。
3. 原 RRArbiter 的轮转状态没有复位，四态仿真中首次竞争会出现未知选择。`ResetRoundRobin2` 明确复位优先级，保持原二态启动时的竞争顺序与接收后轮转策略；旧实现失败和修复后通过的 VCS 用例均保留。
4. VCS 默认优化配置在动态 F2 序列中出现数值差异。固定 `-full64 -debug_access+all` 并增加可复现回放；算术 RTL 未为该工具问题改变数值语义。
5. SRAM 四态监测按同步模型的实际消费时点采样，避免将 tCQ 传播期间误判为有效读数据；有效读数据仍必须完全已知。
6. 外部私有模型路径和早期缺少摘要 schema 的检查点均按实际文件哈希验证。兼容旧身份不允许跳过未参与摘要的模型文件身份检查。
7. 重建输入目录时清除旧快照模块，避免多次生成后混入不再使用的模块文件。旧尝试的输入和日志保留在本地 attempts。
8. N7 完整 GEMM 门级回放中，复位期间为零的 MAC 计数在空闲周期被无效 FIFO 元数据的 X 污染。定位实验在不注入 token 时将格式、掩码和上下文置零后，原先失败的首个描述符得到正确完成计数和输出。现 `System.scala` 在阵列边界限定这三组控制信号；有效 token 的值与时序保持原定义。该定位实验使用内部 force，仅用于诊断，不能作为修复通过的验收证据；新 RTL 的完整基线、交叉回归与门级检查必须重新执行。

## 当前已取得的证据

空闲元数据修复后，ASAP7 基线和 N7 VCS 回归分别通过 65 项检查。两份回归均包含 DRAMSim3 长 K，见 `artifacts/tsmc7_migration/baseline_qualified/acceptance.json` 和 `artifacts/tsmc7_migration/n7_validation_v4/vcs/acceptance.json`。完整 8×8 在两个工艺的功能仿真中有 41,447 条一致的协议和周期事件。N7 VCS 的 40 个描述符覆盖全部格式，核对 41,282 个输出字节和 166,050 次 MAC。

当前双模拟器验收使用 `n7_validation_v5` 的同一份 RTL。VCS 已通过 65 项检查，Verilator 已通过常规 2×2、8×8 及四种存储时钟相位。2×2 的 19,415 条、8×8 的 41,447 条及每种相位的 3,197 条协议和周期记录逐条一致，报告在 `artifacts/tsmc7_migration/qualified_cross`。四项长 K 独立描述符均在两端通过，输出和周期记录一致。Verilator 的全地址 scratch 检查延长预算后通过，37,896 笔事务和流量统计与 VCS 一致。

同一冻结源码的独立 2×2 阵列回归在 VCS 和 Verilator 上均通过 748 次读回、34,969 次 MAC 及独立周期模型核对。两端的读回、标志和周期记录逐条一致，报告在 `artifacts/tsmc7_migration/n7_validation_v5/standalone_array2`。

以下结果来自空闲元数据修复之前，供追溯：

- 修复后的 ASAP7 完整基线：`artifacts/tsmc7_migration/baseline_postfix/acceptance.json`。
- 修复后的原生 N7 VCS 完整功能回归：`artifacts/tsmc7_migration/n7_validation_v3/vcs/acceptance.json`，64 个步骤通过。
- 修复后的原生 N7 Verilator 完整功能回归：`artifacts/tsmc7_migration/n7_validation_v2/verilator/acceptance.json`，62 个步骤通过。两个冻结版本的 GEMM RTL 摘要相同；VCS 专用四态监测修正在独立 cohort 中保留。
- 原生 N7 的 VCS/Verilator 复核：2×2 为 19,415 条、8×8 为 41,447 条、0/250/500/1500ps 四种存储时钟相位各 3,197 条协议及周期事件完全一致，见 `artifacts/tsmc7_migration/native_postfix_cross`。
- 修复后的 ASAP7 与 N7 完整 8×8 GEMM：41,447 条协议及周期事件一致，见 `artifacts/tsmc7_migration/postfix_full8_migration_comparison.json`。
- N7 ALU、PE、阵列的已声明数值覆盖模型均 100%；固定分母和未命中项保留在各自 functional_coverage.json。这不是 RTL 代码覆盖率或物理时序覆盖率。
- 原生 SRAM 适配层的独立综合等价、真实模型功能回归，以及 ALU/PE 综合等价的工具日志位于 `.build/tsmc7`。每项仍须检查其对应源身份，不能仅凭路径复用。

最新 N7 VCS 的 DRAMSim3 长 K 组通过 I32/I64、K=65535/65536 共 4 个描述符、262,142 次 MAC 和 56 个输出字节。Verilator 的早期 DRAMSim3 尝试达到运行预算后超时或停止。此前 62/64 步的完整回归产生在该边界组加入之前。

标准全格式 GEMM、预取、复位和相位组使用 DRAMSim3。当前长 K 跨模拟器组使用带随机反压的内存事务 BFM，继续执行真实 RTL DMA、原生 N7 SRAM 和完整阵列；报告明确记录 `dram: false`，不将其称为 DRAMSim3 覆盖。`--k-boundary-dram` 可额外运行 DRAMSim3 长 K；已取得的 VCS DRAMSim3 长 K 证据保留。原生 Verilator 的 4 小时/12 小时 DRAM 组预算不足，超时或停止记录不计作数值通过。

## 物理审查中处理的工具问题

交付的 physicalonly NDM frame 在切换所选 15M 技术后会报 NDM-111。现从同版本原始标准单元 LEF 与八个时序角重新建立 NDM，重新打开检查 1,154 个单元且无该警告；旧 frame 的工程试跑不能用于最终验收。

父设计 elaboration 会重新生成部分参数化 FP64 子设计，而导入同名结构时 link 又可能优先采用检查点中的旧定义。完整 GEMM 的映射审查据此发现残留 GTECH。现在父设计 elaboration 之后导入独立 `SIMD_NATIVE_` 命名空间的已映射结构网表并核对 PE 端口绑定。早期尝试从旧检查点重绑 PE 后出现 20 个等价失败点，报告保存在 `.build/tsmc7/gemm2/formal/failing.rpt`。

最新 2×2 从修复后的 RTL 重新综合，网表通过零未映射、零非预期黑盒、零锁存器及真实 SRAM 2/4/2/8 分组检查，见 `.build/tsmc7_qualified/gemm2/synth`。原生库 VCS 门级仿真通过全部 40 个描述符和 19,250 个输出字节。与 RTL 的 19,415 条协议及周期事件一致，见 `artifacts/tsmc7_migration/qualified_cross/mapped_gemm2.json`。仿真使用综合网表且未标注 SDF。综合估算的 setup 最差裕量为 −184.47ns，路径经过高扇出 PE 读上下文选择。需要在物理优化后重新测量。

2×2 的首轮整机等价使用串接的 PE 与整机指导文件，辅助浮点单元出现 20 个失败点。现从同一整机 RTL 快照单独证明引入的 PE 网表，再使用该已证明的 PE 作为整机参考的一部分，整机验证仅加载对应的整机综合指导。PE 的 14,683 个和整机的 193,904 个比较点全部通过，16 个 SRAM 实例一一匹配。证明链与网表、RTL 和工具日志身份记录在 `.build/tsmc7_qualified/gemm2/formal_composed/evidence.json`。

完整 8×8 的 N7 DC 综合已用 32,586 秒完成，绑定 64 个原生映射 PE 和 16 个原生 SRAM。VCS 综合网表回归通过 11 种格式、40 个描述符，41,447 条协议和周期记录与同一 RTL 快照逐条一致。当前尚无完整 8×8 布线数据库、DEF 或 GDS。

2×2 和 8×8 在最终布局均出现 ICC2 `LGL-164`，日志中的候选位置集中在 SRAM 阵列及其边缘。2×2 原运行随后发生段错误。8×8 已保存 `initial_place` 和 `initial_drc`，重试从 `initial_drc` 恢复。修复流程用数据库中 16 个 SRAM 的包围盒和原有间距生成硬布局禁区，边缘对齐标准单元 site；如已有逻辑单元占用禁区，清除其放置状态并重新做增量粗布局。进入 CTS 前要求禁区内逻辑单元为零，并执行完整 `check_legality`。保留原先的 N7 规则和 SRAM 布线资源。旧 8×8 试跑日志在 `.build/tsmc7_qualified/gemm8/physical_overlap_20261116`，2×2 修复验证在 `.build/tsmc7_qualified/gemm2/overlap_probe_20261116`。

11 月 16 日核对旧日志中 2×2 的 4,067 次和 8×8 的 496 次报告位置，全部落入该禁区。故障注入试验确认叶级查询发现放入禁区的嵌套 PE 单元，清除放置状态后该单元退出查询结果。8×8 从 `initial_drc` 恢复时按几何包围框筛出 26,961 个候选单元，清除其放置状态后进入增量粗布局。初始优化后也保存 `initial_opto`，以便后续从最终布局前恢复。

11 月 18 日，两个规模都在拥塞驱动布局完成后调用的全块 `legalize_placement` 中长时间未更新进度。30 秒采样期间，两项作业的主线程分别消耗约 30 秒用户态 CPU，均无磁盘读写增量。2×2 的 `initial_opto` 独立审查中，几何包围框筛出的 1,252 个候选在使用实际放置边界复核后为零。查询改用 `boundary_bounding_box`，排除引脚或工艺图形伸出单元边界造成的误判。保留原运行，并从 2×2 检查点复制独立作业，直接测试增量合法化及降低局部布局密度的表现。证据位于 `.build/tsmc7_qualified/gemm2/legalizer_diagnosis_20261118`。全块合法化内部停滞原因及最终验收仍待确认。

8×8 的 `initial_opto` 按实际放置边界复核也没有逻辑单元侵入 SRAM 禁区。2×2 的直接增量合法化达到 13%，仅降低局部密度的复跑在最终合法化达到 5%，均未完成。8×8 重试从已核对的 `initial_opto` 数据库及同一 SVF 继续，使用 ICC2 的 `place.legalize.limit_legality_checks` 将单个单元的候选失败搜索上限设为 5,000。最终布局和最终优化分别保存检查点。每个阶段独立执行全块合法性检查，若有剩余违例则执行一次增量合法化并复查。进入 CTS 前仍要求零合法性违例且无逻辑单元侵入 SRAM 禁区。该改动限制搜索范围；全部 N7 合法性规则仍用于检查。

完整 8×8 首轮 Formality 在连续三个多小时未更新比较点汇总后受控中断，工具收齐工作进程的结果并保存会话。保存状态为 1,274,772 个通过点、2,862 个待验证点、零失败及零中止。待验证点包含 `pes_6_5`、`pes_6_7` 各 585 个、阵列数据寄存器 896 个、Tile 数据寄存器 699 个、写 DMA 94 个、完成 FIFO 3 个。抽样中最大的逻辑锥位于两个 PE 的浮点流水级，包含约 2.17 万个节点。`analyze_points` 还识别出写 DMA 的加法数据通路。诊断证据位于 `.build/tsmc7_qualified/gemm8/formal_diagnosis_20261112`。

从原会话使用 Formality 备用策略 `s3` 继续整机增量验证，综合网表及 RTL 保持同一身份。11 月 12 日 14:42 报告全部 1,277,634 个比较点通过，零失败、零中止、零待验证。随后核对 16 个 SRAM 黑盒均逐个匹配。最终证据位于 `.build/tsmc7_qualified/gemm8/formal_resumed_s3_20261112`。流程已改由 Formality 管理超时，并在未能完成证明时保存会话、状态和待验证点。

ICC2 必须启用 `set_technology -node 7` 的先进节点规则，并在布局前提供原生 filler 规则。M0 电源轨采用原生引脚掩码并检查标准单元阻挡。修正后小设计的布局前 PG 检查为零；这项局部证据不能替代最终布线、连通性和时序验收。DRC 容器必须先打开再查询，并完整导出后关闭，不能将关闭的容器误计为零。

使用原厂 LEF 重建 NDM 时，filler、tap、endcap 的角色由 Library Manager 显式设置。ICC2 重开库后确认 8 个 filler、1 个 tap 和 2 个 endcap 类型已保存。ICC2 读入选定技术文件后金属层方向为 `unknown`。从同一 15M 工艺栈的原厂技术 LEF 读取方向，并按单元引脚设置 M0–M3 轨道掩码后，四反相器试验在 ICC2 中得到零布线违规、零开路。此前小设计使用 M2 单色引脚网格，信号布线切换到同一节距和原点的双颜色网格，该试验通过 CDC 小设计的信号布线及短路检查。

11 月 19 日核对完整 8×8 的有界搜索结果，167,320 个单元无法合法化，布局后的独立检查记录同数量的引脚颜色和电源图形规则违例。失败单元共涉及 151 种原生标准单元，全部具有 M2 引脚且 LEF 对称性为 Y。对这些单元及两个参考单元建立 153 单元回放，原 M2 单色轨道产生 151 个不可合法化单元，交替双色轨道下全部合法性违例为零。生产配置据此将布局和 CTS 的 M2 轨道改为同一节距、原点的交替双色网格，重开旧检查点时重新应用轨道。证据位于 `.build/tsmc7/tool_probes/n7_unplaceable_references_20261119`。SRAM 禁区内早期插入的 tap 和 endcap 按实际放置边界筛出并移除，其余逻辑区域的物理辅助单元继续使用配套库。

2×2 的失败 `final_place` 检查点经轨道修复和禁区物理辅助单元清理后，增量合法化完成，可移动单元的重叠、引脚颜色和电源图形规则违例均为零，检查只剩 16 个固定 SRAM 与整片硬禁区的重叠。禁区随后以几何布尔运算扣除 16 个宏本体，并分解为 25 个矩形通道，只禁止标准单元占用宏之间的空白区域。11 月 19 日 09:00 独立全块检查报告包括固定宏在内的全部合法性违例为零，SRAM 区域内逻辑单元数也为零。8×8 从保存的失败 `final_place` 检查点应用同一修复，仍待完整规模复查。诊断目录为 `.build/tsmc7_qualified/gemm2/m2_track_repair_20261119` 和 `m2_channel_repair_20261119`。

StarRC 先前的四对短接来自默认 NDM 视图。对照 ICC2 的原生提取命令，将 `BLOCK` 显式指定为设计和布线检查点。选择同一 CDC 数据库的 `CdcProbeV2/trial_routed` 后，StarRC 报零短路、零开路，SPEF 保留 715 条网、21,323 个电阻及 2,574 个引脚连接。另选 ECO 检查点得到 21,321 个电阻，验证了检查点切换。生产流程保存并校验最终布线检查点的 SHA256，StarRC 和 PrimeTime 的结果与该检查点及布线网表绑定。实际导体的短路或开路仍导致验收失败。

同一 CDC 布线检查点的 TT25 PrimeTime 回放对全部 715 条引脚到引脚的网络标注 RC，16 条 Gray 总线偏斜检查通过。实测 setup WNS 为 +0.650061ns，hold WNS 为 −0.023286ns，hold TNS 为 −1.539848ns，共 118 个 hold 违例端点。流程保存全局 TNS 和端点数。块边界使用固定 50ps 输入转换时间，报告中仅逐项解释经 PT 数据库核对了全部四种输入转换值的驱动单元提示，保留原始 `check_timing` 报告。

对 CDC 小设计实际执行 `route_opt` 和增量详细布线后，重新提取其 `incremental_trial` 检查点。StarRC 无短路或开路，PrimeTime 标注全部 922 条引脚到引脚的网络。TT25 下 setup WNS 为 +0.589449ns、hold WNS 为 +0.021202ns、两项 TNS 均为零，16 条 Gray 总线均通过偏斜检查。证据保存在 `.build/tsmc7/tool_probes/cdc_final_incremental_pt`，仅覆盖该小设计的 TT25 试验。

单 SRAM 试验使用 M4 电源条接入 M3 长引脚，VDD/VSS 各有一个连通网络和一个块级端子。ICC2 在电源布线前后都报告相同的 6 个宏内部 M3 间距标记。对未修改的原厂 SRAM GDS 单独执行 104 个相关原厂 M3 颜色与间距检查，结果均为零。流程保留所有原始报告，只将同一 LEF/GDS 和规则身份下、完整匹配已核对几何指纹的标记列为已解释。新标记、短路和开路仍导致失败。

DC、ICC2、PT 的约束接口按本机文档和独立 CDC 小设计验证。约束使用真实寄存器数据/时钟角色，核对 8 个 FIFO 的 16 条 Gray 总线和单独的双级 toggle 同步器；第一级不能旁路第二级。只豁免对应异步第一级的 hold 和外部复位断言端点。

时序覆盖保留原始分母、条件检查及全部未测项。异步复位数据引脚的最小脉宽不能在静态分析中凭空赋予时钟；它们作为明确列出的动态检查保留，并要求最终 SDF 复位回归验证。功能时钟的 no_clock、未知例外或缺少明细仍失败。

StarRC 的 `TEMPERATURE_SENSITIVITY: YES` 在本机生成默认温度组并忽略单独的 `OPERATING_TEMPERATURE`。逐温度提取改用 `NO`，并核对 SPEF 所记录的实际工作温度和物理单位。`1000 FF` 与 `1 pF` 等价。早期 CTS 快照保留了温度相关电阻，但有几何告警且缺少引脚连接。四反相器试验确认 StarRC 默认会丢弃被识别为无掩码的图形。启用 `DPT: YES` 后，即使将无掩码图形设置为报错，也能从 NDM 提取全部 5 条网、10 个引脚和 71 个电阻，且无开路告警。工具为 M0–M3 的派生掩码层报告无电气连接，实际导体或通孔的连接告警仍导致失败。完整 GEMM 的提取与时序需要在通过布线审查的数据库上执行。

只有完整 8×8 的等价、布线、电气、40 个 PVT/RC 时序场景及规定的门级/SDF 检查全部通过，才能给出最终实现完成标志。固定架构和频率不因违例改变。
