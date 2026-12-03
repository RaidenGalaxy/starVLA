# TSMC N7 SIMD 阵列与 PE 架构评审

## 结论

新版保留共享 F2 流水、定点格式编码及 FP32 累加语义，移除了 INT64 乘积拼接、144 位整数累加和辅助 ALU 的 INT64 转 FP32 通路。新版对本地宽度可变的 GEMM 有明确价值。芯片面积收益集中在 PE 算术单元，长 K 数值行为与现有软件保持一致。针对大模型，输出列方向的 SIMD 在宽矩阵上能发挥作用，低批量解码、外部取数和分组缩放是需要单独衡量的成本。

保留共享 F2 和输出驻留适合现有接口与逐项 FMA 数值语义。8×8 阵列在宽 N 的 prefill 上能利用低精度并行度，PE 的跨类型复用也深入到乘积生成、压缩和进位树。按端到端吞吐判断，当前设计先受 DRAM 请求和 tile 复用限制，低批量 decode 又受活动行数限制。Ten-Four 和 MFSA 的优势集中在每个输出同时规约多个 K 项，使用更少的规格化和舍入阶段。是否引入这类规约，应由真实模型的数值误差与每个有效 MAC 的系统成本共同决定。

| 接口域 | 支持的计算或结果格式 |
|---|---|
| PE、阵列与 GEMM 计算 | I4、I8、I16、I32、F4、F8、F16、BF16、F32 |
| GEMM 写回转换 | 在常规结果格式之外，仍支持 `outputFmt=4` 的 I64 和 `outputFmt=10` 的 F64 |

[PE 微架构图 · PDF](../../artifacts/shared_arithmetic/int64_core_removal/deliverables/pe_microarchitecture_shared.pdf) · [PE 微架构图 · SVG](../../artifacts/shared_arithmetic/int64_core_removal/deliverables/pe_microarchitecture_shared.svg)

## 微架构与资源复用

- 8×8 中的 streaming PE 实现 MAC。每笔发射将 A 的低位元素广播到多个 lane，B 按格式取片。各 lane 对应不同输出列，S1 每 lane 压缩两个乘积行和一条 C 行，S2 解析分块进位。I32 在每个活动 lane 保留 64 位乘积、80 位累加和第 81 位溢出判定。低精度状态占满时，FP4 或 INT4 每 PE 使用全部 512 位结果容器。
- 共享覆盖 **radix-4 Booth 部分积及其 CSA、乘积行与 C 的 3:2 CSA、8 位分块局部加法及块间前缀进位**。FP 仍使用独立的输入扩展、指数和特殊值处理、C 对齐、前导零/规格化、RNE 与异常选择。掩码关闭时输出选择原 C，并屏蔽对应标志。
- 门级审计沿每个乘法器的输入扇入同时追踪整数原始操作数与 FP 尾数，确认两条乘积行只进入同 lane 的压缩器。共享和同时连接整数结果寄存器及 FP 的低 76 位求和输入。两个交叉乘法器及六条附加输入消失。lane 0、1 的共享和均为 81 位，各有三条输入。
- 16 个乘法槽按最大支持格式分为 2 个 33×33、2 个 17×17、4 个 9×9 和 8 个 5×5，包含整数符号扩展位。位宽分级避免为只处理 FP4/INT4 的 lane 配置宽乘法器。同 lane 的 INT、FP 靠格式选择复用，同一请求中的活动 lane 采用同一计算格式。77 位尾部 lane 仍承担 FP32 C 对齐及规格化所需的求和宽度，因此低精度输入缩小的主要是乘积逻辑与输入带宽。
- 两个算术捕获边沿支撑不同上下文逐周期发射。普通 PE 的回读校验观测到两周期响应、同上下文三周期发射间隔，阵列调度器为 streaming 路径保留四周期反馈间隔。存储银行的面积、上下文切换控制与反馈路径均应计入吞吐密度，单独统计 MAC 逻辑会低估这部分开销。

## 宏观数据流

A 从西向东移动，B 从北向南移动，C 在对应 PE 的上下文寄存器中驻留。阵列拥有 64 KiB 分布式累加状态（64 × 16 × 512 位）。另有 128 KiB 单端口 SRAM，分给 A、B、C 和分组汇总。输入 tile 从 SRAM 进入 wave FIFO 后，当前计算与下一 K tile 的读取可以重叠。小 M 首先限制活动 PE 行数，N 尾列还限制每个 PE 的活动 lane 数。小形状下，填充、排空、反馈等待及总线对齐的开销不能由理论 lane 倍率推导。

分组量化使用已有 FP32 scale，组末经过辅助 ALU 缩放并在汇总区回读写回。该实现支持软件选择的分组和现有 W4A8、W4A4、W8A8、FP4、FP8 路径。评估原生 MX 时，需要同时计量 scale 元数据、辅助计算、跨组累加和数据布局。I64、F64 写回在存储域对缩放后的 FP32 结果转换，与 64 位 SRAM 字、地址和打包端口是不同的接口层级。

| 代表性 RTL/DRAMSim3 形状 | 模式 | 计算段有效 MAC/cycle | 端到端有效 MAC/核心周期 | PE / lane 利用率 | DRAM 读 KiB |
|---|---|---:|---:|---:|---:|
| 16×256×1024，prefill | BF16 | 199.80 | 0.580 | 78.0% / 100% | 9216 |
| 16×256×1024，prefill | FP8 | 327.68 | 1.160 | 64.0% / 100% | 4608 |
| 16×256×1024，prefill | FP4 | 341.33 | 2.313 | 33.3% / 100% | 2304 |
| 1×256×1024，decode | BF16 | 25.92 | 0.271 | 10.1% / 100% | 520 |
| 1×256×1024，decode | FP8 | 43.57 | 0.530 | 8.5% / 100% | 264 |
| 1×256×1024，decode | FP4 | 45.51 | 1.043 | 4.4% / 100% | 136 |
| 7×19×65，尾块 | BF16 | 22.40 | 0.301 | 14.7% / 59.4% | 31.0 |
| 7×19×65，尾块 | FP4 | 22.40 | 0.261 | 14.7% / 14.8% | 19.4 |
| 7×19×65，尾块 | W4A8 | 22.40 | 0.099 | 14.7% / 29.7% | 37.3 |

计算段用各 tile 的实际核心周期求和。端到端计算从描述符开始到 DRAM 写回排空的配置核心周期，使用 1,000/2,000 ps 核心/存储时钟和 DRAMSim3。PE 利用率为发射向量数除以核心计算周期与 PE 总数的乘积。lane 利用率为有效 MAC 除以发射向量数与每格式 lane 数的乘积。19 组同激励的新旧版结果和观测计数完全一致。另有 30 个分组描述符通过精确数值检查，两版均为 5,190 计算周期和 269,696 B DRAM 物理流量。这批输入是可复现的合成矩阵。仓库现有报告引用了真实 Qwen 数据，工作区未找到可用的对应权重或输入文件供本批复跑。 [19 组工作负载数据](../../artifacts/shared_arithmetic/int64_core_removal/workloads/workloads.csv) · [30 个分组描述符](../../artifacts/shared_arithmetic/int64_core_removal/candidate/grouped/metrics.json)

宽 prefill 从 FP8 改用 FP4 后，计算段增加约 4.2% 的有效 MAC/cycle，完整命令接近 2×，与 DRAM 读流量减半一致。N=256 时 FP8 使用 4 个并行上下文，FP4 使用 2 个，低于四周期反馈间隔并引入 3,584 个等待周期。decode 的 PE 利用率最高约 10.1%，活动 PE 的 lane 在宽 N 中填满。配置时钟下约 90% 的存储域活跃时间用于打包控制和 DRAM 等待。FP8 decode 启用现有预取后从 0.521 提升到 0.530 有效 MAC/核心周期，算术周期相同。BF16 prefill 启用预取后从 0.579 提升到 0.580，2 MiB 的 SRAM 写入中只有 1,552 B 的预取写入与核心活动重叠。

三种 FP 宽 prefill 的实际 DRAM 读带宽均约为 1.30 GB/s，运行时观测到最多一笔读和一笔写在途。BF16 形状的 DRAM 读量约为一次读完 A/B 所需字节数的 16.9 倍。与 64 位 DDR4 数据总线在 1 ns tCK 下的 16 GB/s 峰值对比，当前发射与搬运方式还有明显开销。后续实验应同时量化读请求并行度、重复取数及打包时序。

当前 tile 顺序先沿 K 推进，完成输出后沿 N 推进，再切换 M 行块。DMA 的读缺失进入独立等待状态，当前请求返回四个 beat 后才能继续打包。结合重复流量和预取对照，应把跨 M 的 B 驻留、64 B 缓存行复用和多请求在途作为独立变量测量。输出驻留能避免跨 PE 传送宽累加值，但也提高了每个 PE 的状态成本。层级综合中，寄存器和控制所在的 PE 本层面积由整体 PE 的 32.5% 升至 37.2%。

尾块的几种窄模式具有相同有效计算段吞吐。FP4 读流量更少，在 19 列下的有效 lane 利用率为 14.8%，地址与打包控制占存储域活跃周期的 56.1%（BF16 为 23.9%）。W4A8 样例启用或关闭预取的结果相同，当前测试的 8 元素组与 K tile 同宽，预取在组边界受限。辅助缩放及转换占 W4A8 存储域活跃周期的 50.6%，另有 4,480 B 汇总读流量。在这两类场景，低精度的访存节省与组内、组间调度开销需要一并计算。

## 与 Ten-Four、MFSA 的对照

| 维度 | 本版 8×8 F2 | Ten-Four | MFSA |
|---|---|---|---|
| 计算与数据流 | A/B 传播、C 驻留。窄输入增加同时计算的输出列数 | Vortex Tensor Core 的四级 FEDP。在一个 dot product 中并行处理多个 K 项 | 16×16 权重驻留阵列。A 向东流动，32 位部分和向南传递。每个 MFPE 内用 DPA 合并多个 K 项 |
| 乘法及累加共享 | 同 lane 的 INT 与 FP 共用 Booth、压缩树和分块进位；FP 单独对齐、规格化 | 相近尾数宽度的 FP 共用类内乘法器，整数也有自己的类内乘法器。INT / FP 共用第三级累加，C 高位另行处理 | 整数复用更宽浮点格式的尾数乘法槽与累加器。FP32、BF16、FP8、FP4 的公开配置每 PE 每周期分别处理 1、2、4、8 个 K 项 |
| 浮点规约 | 每个 K 步执行一次 FP32 FMA 舍入，各 lane 互相独立 | 用指数差矩阵选最大指数，将乘积与 C 一起对齐、压缩，最后规格化与舍入 | 先压缩一组 K 项，再与 C 对齐，集中做一次规格化与舍入 |
| 缩放与掩码 | 组末 FP32 scale 及汇总 SRAM。mask 与操作数隔离 | 对支持的 MX 模式在乘积指数侧引入 scale。零检测可关闭部分 lane 的流水时钟 | OBSR 在块边界重标定运行部分和。论文另外评估了带小数 scale 的 NVFP4 |

Ten-Four 的指数矩阵面向多输入对齐，可降低关键比较层数，代价随输入数平方增长。现有 PE 每 lane 只需把一个加数与一个乘积配对，这项技巧适合未来的跨 K 融合原型。Ten-Four 的稀疏门控与本版 mask 的收益也有不同的物理来源。比较时应查看相关时钟引脚与组合切换，并使用相同的有效 MAC 作为分母。 [Ten-Four 原文 §§III–IV](https://arxiv.org/html/2512.00053v3)

MFSA 用固定 32 位部分和互连换取跨格式一致的阵列数据流。相同定点语义下，本阵列显式支持 I32 的 80 位累加与较长 K，对比 MFSA 整数能力应另外核对累加精度。MFSA 的 DPA 与本版逐项 FMA 的浮点运算顺序不同。采用 DPA 须先比较逐层误差和特殊值行为，再比较面积与吞吐。其 28 nm、1 GHz、16×16 布线报告中的 0.512、1.024、2.048、4.096 TOPS 对应上述四种 FP 模式。按 2 ops/MAC 换算后，才能与本地 MAC/cycle 对照。 [MFSA 原文 §§II–IV、VI](https://arxiv.org/html/2610.19645v1)

MFSA 的同吞吐单格式对照中，级联 FMA 相对 DPA 的面积倍数在 BF16、FP8、FP4 分别为 1.5、2.5、4.5。这个对照量化了 K 内融合的收益，适合作为候选架构实验的比较口径。OBSR 降低的是为 MX 增加的面积与能耗，其数值与本次删除 INT64 的面积差衡量不同的硬件边界。 [MFSA §IV](https://arxiv.org/html/2610.19645v1)

本 PE 在 FP32、BF16、FP8、FP4 下的峰值分别为每周期 2、4、8、16 MAC，对应 64 位 B 打包和多个独立输出。MFSA 同格式的每周期 1、2、4、8 MAC 来自 24×24 多模式尾数乘法器分割后在单 PE 内规约多个 K 项。两个数列的翻倍趋势相似，输出数、输入带宽、每 PE 面积和舍入位置均有差异。FP8 格式也需匹配具体位编码，本版为 E5M2。Ten-Four 的 FPGA 数据按 warp 与 Tensor Core 配置报告，引用时保留处理单元边界。 [Ten-Four §§II–IV](https://arxiv.org/html/2512.00053v3) · [MFSA §II-B](https://arxiv.org/html/2610.19645v1)

Ten-Four 的 1.58 GHz 来自 ASAP7 典型角综合，另有独立 FPGA 实验。MFSA 的结果来自 TSMC 28 nm 布线后设计。本工程的 N7 PE、N7 8×8 GEMM 系统、FEDP 和 MFPE 各有不同测量边界。报告中比较可归一化的每周期操作量、规约与移动成本，本地面积、功耗和裕量仅用于两版 N7 同类块对照。 [Ten-Four IV-C](https://arxiv.org/html/2512.00053v3) · [MFSA III–IV](https://arxiv.org/html/2610.19645v1)

## 后续优化优先级

| 优先级 | 调整方向 | 验证方法 |
|---|---|---|
| 签核前 | 按 DRC 类别定位剩余几何问题。用阵列集成预算核对 PE 的 seed、read、format 接口延迟 | 在保留布局与网表证据的前提下复查 open、short 和填充，重新提取，分别核查 PE 引脚路径与核内路径的多角 setup、hold |
| 1 | 压缩描述符的打包及 DRAM 等待，测试 B tile 跨 M tile 复用，将低批量 decode 的 PE 行利用率纳入调度 | 保持数值输出一致，比较每命令字节数、突发次数、有效带宽和不可重叠周期，再检查小批量延迟 |
| 2 | 针对 S2 的块进位、首位选择、规格化和 RNE 测试局部并行化或重新分段 | 复测取消、次正规数、RNE 和 flags，比较提取后 setup/hold、反馈 II、面积与功耗 |
| 3 | 若目标模型使用 MX，评估 E8M0 在组边界就地更新。若需要更高 K 方向密度，评估 BF16/FP8 DPA | 在真实 prefill/decode 层验证舍入、特殊值和跨组误差，再测每周期工作量、部分和流量和面积 |

## 单 PE 实测

| TSMC N7 streaming PE 指标 | 修改前 | 修改后 |
|---|---:|---:|
| 综合单元面积，µm² | 16,436.47 | 14,379.55 |
| ALU 层级面积，µm² | 11,089.09 | 9,030.07 |
| PE 本层面积，µm² | 5,347.38 | 5,349.48 |
| 布局前最差 setup，ssn40，ps | −487.3 | −484.9 |
| 布局前最差 hold，ffn40，ps | −29.5 | −29.5 |
| INT8 动态能耗，有效 pJ/MAC | 3.543 | 3.523 |
| BF16 动态能耗，有效 pJ/MAC | 5.901 | 5.850 |
| INT8 四路掩码后动态能耗，有效 pJ/MAC | 6.094 | 6.057 |

综合单元面积下降 12.5%，ALU 层级下降 18.6%。PE 本层包含上下文、结果写回和控制，其面积基本持平。两版使用相同 N7 库、1 ns SDC 和 DC 映射策略，DC 的并行核数分别为 6 和 8。新版布局前 ssn40 的 S1 共享、S2 浮点路径 WNS 分别为 −414.9 ps 和 −484.9 ps。删减主要改善面积，S2 FP 仍决定慢角表现。典型角和快角最小延迟列的 VCS 回放各匹配 194/194 笔。慢角最大延迟列匹配 71/194 笔，记录 741 条动态时序检查事件。布局前结论采用 ZeroWireload 和理想时钟。 [新版路径报告](../../artifacts/shared_arithmetic/int64_core_removal/candidate/prelayout/index.html) · [PE 微架构与回放](../../artifacts/shared_arithmetic/int64_core_removal/pe_cycle/deliverables/index.html)

新版最差 setup 从 lane 15 的块进位生成寄存器到该 lane 的 FP32 指数输出寄存器。路径经过进位树、反向幅值判定和首位选择，随后进入 FP 指数及舍入结果逻辑。慢角路径上的 `reverse_magnitude` 扇出为 27，首位选择数据约在发射边沿后 628 ps 到达 FP 侧。lane 15 属于 FP4 专用窄指数组，说明最宽整数路径已删掉后，仍要检查窄模式共用 FP32 累加后处理的时序。S1 当前最差路径则由 `ctx[1]` 发起，经 C 状态选择到 lane 6 的分块传播寄存器。 [S2 路径](../../artifacts/shared_arithmetic/int64_core_removal/candidate/prelayout/sta/ssn40/S2_fp.rpt) · [S1 路径](../../artifacts/shared_arithmetic/int64_core_removal/candidate/prelayout/sta/ssn40/S1_shared.rpt)

功耗对照使用 TT25、1 ns、零延迟门级 VCD 与 ZeroWireload。相同激励覆盖 128 个请求，并统一计入复位与排空。PrimeTime 报告两版的综合不变量点活动回标均为 100%。删减使三组有效 pJ/MAC 下降约 0.6%–0.9%。INT8 的四路掩码使新版总动态功率约下降 14%，有效 MAC 数减半，每有效 MAC 能耗上升。ICC2 最终网表中的集成时钟门控单元计数为零。掩码的收益主要来自操作数隔离和数据保持，而时钟引脚及上下文等固定开销仍影响稀疏工作。布局前功耗模型未纳入实际时钟树和布线电容。 [双版本功耗记录](../../artifacts/shared_arithmetic/int64_core_removal/pe_power/comparison.json)

对两版 ICC2 初始布局及高扇出修复后的检查点，应用相同的全局布线诊断。可移动单元面积从 17,428.90 降至 15,300.66 µm²，物理单元总面积从 20,506.84 降至 17,987.08 µm²。双向 GRC 溢出数从 1,147 降至 992，最差 setup 估算约从 −560 变为 −550 ps。该结果使用 CTS 前全局布线和估算 RC，高扇出理想时钟不参与实际布线和寄生推断。 [ICC2 双版本全局布线诊断](../../artifacts/shared_arithmetic/int64_core_removal/global_route_diagnostic.json)

两版均已完成 8×8 分层面积对照。外层 RTL 在相同 N7 库、1 ns 约束下映射，综合后校验 64 个 PE 边界和 16 个原生 SRAM。再将已通过 Formality 的对应 PE 单元面积代回，系统分层合计从 **1.312 降至 1.179 mm²，减少 10.15%**。64 个 PE 的面积小计从 1.052 降至 0.920 mm²，外围从 0.260 降至 0.258 mm²。外围的辅助 ALU 由 11,317 降至 10,099 µm²，SRAM 合计均为 61,396 µm²。本表描述受保护 PE 边界下的分层综合面积。报告提交时，两版另行启动的完整系统综合仍在运行。 [8×8 分层综合证据](../../artifacts/shared_arithmetic/int64_core_removal/array_boundary.json) · [完整流程状态](../../artifacts/shared_arithmetic/int64_core_removal/backend_status.json)

两版标准 ICC2 流程已完成 CTS 和初始详细布线。该检查点的网表单元面积由 18,862.23 降至 16,644.22 µm²，物理单元总面积由 21,940.17 降至 19,330.65 µm²。独立重开检查点执行 `check_routes -report_all_open_nets true`，分别报告 929 和 905 个 DRC，两版均无 open net。ICC2 基于该检查点的报告中，最差 setup 裕量为 −141.5 和 −131.8 ps，最差 hold 为 −85.9 和 −106.8 ps。新版 setup 的关键路径从 B 输入到 S1 分块传播寄存器，最差 hold 落在 C 掩码旁路的两级寄存器之间。新版面积收益持续存在，hold 是初始布线后必须单独处理的约束。完整后端状态按实际检查点、寄生与 STA 证据更新。 [后端进度](../../artifacts/shared_arithmetic/int64_core_removal/backend_status.json)

两版初始详细布线导出的逻辑网表均以对应源 RTL 和同检查点 SVF 通过 Formality，未使用黑盒。该证据绑定初始路由网表的哈希。 [初始详细布线等价证据](../../artifacts/shared_arithmetic/int64_core_removal/initial_route_formality.json)

两版随后完成 ICC2 `route_opt`。该检查点的 setup WNS 在 ssn40 为 −112.3 和 −115.9 ps，hold WNS 为 −26.6 和 −30.7 ps。新版 setup 由格式输入到 lane 12 的 S1 分块传播寄存器，旧版由上下文输入到 S2 的首位选择寄存器。结合初始详细布线的路径变化，后续时序优化需要同时观察 S1 的格式、上下文扇出和 S2 的浮点后处理。这里使用 ICC2 的优化检查点报告。 [旧版 setup](../../artifacts/shared_arithmetic/int64_core_removal/baseline/physical/pe1_streaming/pnr/route_optimized_setup.rpt) · [新版 setup](../../artifacts/shared_arithmetic/int64_core_removal/candidate/physical/pe1_streaming/pnr/route_optimized_setup.rpt)

| ICC2 最终布线检查点 | 旧版 | 新版 |
|---|---:|---:|
| 网表单元面积，µm² | 21,113.06 | 18,934.86 |
| 单元总面积（包含物理填充等），µm² | 41,057.29 | 35,944.75 |
| ICC2 setup WNS，ps | −112.5 | −117.4 |
| ICC2 hold WNS，ps | −26.7 | −30.7 |
| 路由器自检 DRC | 58 | 66 |
| 计入用户和固定形状的最终布线 DRC | 104 | 275 |
| 连通性审计短路 | 1 | 0 |
| 开路 / 浮空路由 | 0 / 0 | 0 / 0 |

最终网表单元面积减少约 10.3%。旧版 104 项 DRC 中，102 项在 M1。新版 275 项中，274 项在 M1，另有 1 项 VIA1。M1 线端禁用间距由 46 项升至 210 项，线端禁布区由 30 项升至 39 项，两类合计占新版的 90.5%。两版放置合法性和电源检查通过，最终导出的逻辑网表分别通过到各自源 RTL 的 Formality 验证，黑盒数均为零。本次使用完整审计的计数作为验收依据，剩余几何违规阻断标准签核流程。 [旧版最终布线验收](../../artifacts/shared_arithmetic/int64_core_removal/baseline/physical/pe1_streaming/pnr/implementation.json) · [新版最终布线验收](../../artifacts/shared_arithmetic/int64_core_removal/candidate/physical/pe1_streaming/pnr/implementation.json) · [旧版规则分组](../../artifacts/shared_arithmetic/int64_core_removal/baseline/final_route_drc/drc_matrix.rpt) · [新版规则分组](../../artifacts/shared_arithmetic/int64_core_removal/candidate/final_route_drc/drc_matrix.rpt) · [旧版 Formality](../../artifacts/shared_arithmetic/int64_core_removal/baseline/physical/pe1_streaming/routed_formal/evidence.json) · [新版 Formality](../../artifacts/shared_arithmetic/int64_core_removal/candidate/physical/pe1_streaming/routed_formal/evidence.json)

对两版初始详细布线检查点，用相同的八组 PVT/RC 配对独立运行 StarRC 与 PrimeTime，采用实际 CTS 时钟和 1 ns 约束。TT25 提取覆盖新版 136,613 条网络，所有有驱动的内部 pin-to-pin 网完成回标。表中 setup 和 hold 均为 WNS。新版在三个慢角的 setup 均有改善，八个角的 hold 值均下降。StarRC 在两版均报告物理短路和缺少金属填充，短路线的寄生参数存在不确定性。这批数据用于定位路径。 [StarRC/PrimeTime 八角对照及 SPEF 哈希](../../artifacts/shared_arithmetic/int64_core_removal/initial_route_extraction_all.json)

| 初始详细布线 PVT | RC | 旧版 setup，ps | 新版 setup，ps | 旧版 hold，ps | 新版 hold，ps |
|---|---|---:|---:|---:|---:|
| tt25 | typical | +171.8 | +151.7 | −70.7 | −80.7 |
| tt85 | typical | +164.3 | +139.9 | −71.2 | −80.7 |
| ssn40 | cworst_CCworst_T | −114.8 | −84.3 | −118.9 | −137.7 |
| ss0 | cworst_CCworst_T | −89.4 | −67.6 | −112.6 | −131.3 |
| ss125 | cworst_CCworst_T | −32.6 | −31.3 | −100.8 | −119.7 |
| ffn40 | cbest_CCbest_T | +291.5 | +255.2 | −64.4 | −70.2 |
| ff0 | cbest_CCbest_T | +282.0 | +243.0 | −64.7 | −70.6 |
| ff125 | cbest_CCbest_T | +246.0 | +197.7 | −66.1 | −72.3 |

ssn40 下，新版的最差 setup 路径从 `initialized_12` 经上下文选择进入 lane 12 的 S1 分块传播寄存器。两版最差 hold 都是 PE 的 seed 数据引脚到上下文寄存器。新版最差路径的数据到达时间为 156.7 ps，捕获时钟树延迟为 218.9 ps，叠加 50 ps 不确定度和 25.5 ps 库 hold 时间后得到 −137.7 ps。该路径在 PE 单块 SDC 中使用 100 ps 输入最小延迟，阵列集成时需同时核对 launch 路径和物理时钟分配。 [新版 ssn40 路径报告](../../artifacts/shared_arithmetic/int64_core_removal/candidate/initial_route_extraction/ssn40/timing.rpt)

最终布线检查点另对最慢和快速压力角重新提取。几何审计仍有违规，两版均使用该检查点的 1 ns 约束和传播时钟做诊断。StarRC 在两版均提示缺少 M0–M3 金属填充，另在旧版报告物理短路。新版共回标 158,305 条有驱动的内部 pin-to-pin 网络及 1,205 条同类边界网络。 [最终布线寄生、STA、DRC 与 Formality 证据](../../artifacts/shared_arithmetic/int64_core_removal/final_route_diagnostics.json)

| 最终布线 PVT | 旧版 setup，ps | 新版 setup，ps | 旧版 hold，ps | 新版 hold，ps |
|---|---:|---:|---:|---:|
| ssn40 | −93.6 | −90.1 | −66.5 | −86.5 |
| ffn40 | +338.7 | +311.1 | −21.4 | −21.5 |

最终慢角的 setup 改善 3.5 ps，hold 降低 20.0 ps。新版最差 setup 从格式寄存器到 flags 输出，最差 hold 从 seed 数据端口到上下文寄存器。快速角最坏 hold 落在共享加法器的同一分块传播寄存器反馈。签核 1 GHz 还需修复几何违规、完成金属填充并收敛多角时序。

## 本地验证与复现

两版共享 F2 在 VCS 的 ALU、普通 PE、2×2 和 8×8 阵列切片上进行同激励对照。新版另外接受独立参考检查和 ALU/PE/阵列覆盖率检查。普通 PE 逐项验证 I32 在 K=65,535 和 65,536 的状态，8×8 GEMM 对应极值描述符通过。写回比较覆盖 265 个 8×8 描述符，包括 I64 和 F64 各 23 个。输出转换单元另外通过 26,264 笔位级测试。七个仿真构建分别以编码 4、10 通过拒绝测试，覆盖 ALU、PE、2×2/8×8 阵列、tile 系统和 2×2/8×8 GEMM。辅助 ALU 对两种编码返回非法并保留原汇总数据。 [功能证据](../../artifacts/shared_arithmetic/int64_core_removal/functional/) · [14 个拒绝测试](../../artifacts/shared_arithmetic/int64_core_removal/functional/compute_rejections/) · [综合网表审计](../../artifacts/shared_arithmetic/int64_core_removal/deliverables/pe_microarchitecture_netlist_audit.json)

从 SIMD 工程根目录加载 `source .deps/env.sh`。使用 `scripts/freeze_verification.py` 冻结源码，两版使用各自的源码快照和输出目录。用 `physical/synopsys.py` 的 `synth`、`equiv`、`constraints`、`pnr`、`routed-equiv`、`extract`、`sta` 运行 streaming PE 链路，参数为 `--target pe --rows 1 --streaming`。当 `pnr` 的完整审计留下 DRC 时，保留检查点、连通性报告和正式签核的阻断状态。本次另用独立目录和对应检查点执行 StarRC/PrimeTime 诊断。用 `--target gemm --rows 8 --stage synth` 在已证明等价的映射 PE 基础上综合完整 8×8 GEMM。用 `scripts/architecture/compare_int64_removal.py` 重放同一组 8×8 VCS/DRAMSim3 轨迹，用 `scripts/pe_timing/compare_shared_power.py` 生成同激励功耗对照。主图及回放按 PE 制图说明复现。 [基线快照清单](../../artifacts/shared_arithmetic/int64_core_removal/baseline/cohort.json) · [新版快照清单](../../artifacts/shared_arithmetic/int64_core_removal/candidate/cohort.json) · [制图说明](../../scripts/pe_timing/README.md)
