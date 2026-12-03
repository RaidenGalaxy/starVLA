# 固定两级 SIMD 脉动阵列（TSMC N7）

Chisel / SystemVerilog / VCS / Verilator / DRAMSim3 工程。固定 8×8、两级算术流水、16 个上下文，支持九种运行时计算格式。单 PE 与 2×2 用于分级验证。

| 项目 | 当前目标 |
|---|---|
| 标准单元 | TSMC N7 H240 / 8P57 / LVT / NLDM，原始供应商库 |
| 核心 / 存储 / DRAM | 1GHz / 500MHz / tCK=1ns |
| SRAM | 128KiB，16 个真实 1024×64 单端口宏；同步读一个存储周期 |
| SRAM 配置 | TS1N7HSLVTA1024X64M4ZHOCP，单电源、无 BIST、无原生写掩码 |
| 工艺单位 | ns / pF；100ps IO 预算、50ps 不确定度、3.898fF 输出负载 |
| 物理工具 | Design Compiler、Formality、ICC2、StarRC、PrimeTime |

功能通过、综合完成和布局布线完成分别记录。频率仍是验收目标，只有完整物理及多角检查通过才能认证。当前执行状态与限制见 [N7 迁移记录](MIGRATION_TSMC7.md)。

## 两级共享算术

各 PE 和辅助 ALU 在 INT/FP 模式间复用 Booth 部分积、压缩树和分块前缀进位网络。每个 lane 的压缩树接收本 lane 的两条乘积行和一条加数行。S1 对齐加数并保存分块和及进位信息。S2 解析进位，再输出整数结果或完成浮点规格化和 RNE。浮点侧仅接收 FP4/FP8 的 lane 在 S2 并行计算局部首位，并利用输入指数范围缩短规格化路径。16 个独立上下文支持 II=1。

计算格式编码为 0–3、5–9。I64 编码 4 和 F64 编码 10 用于 `GemmDescriptor.outputFormat`，在存储时钟域对缩放后的 FP32 结果做写回转换。能力清单的 `formats` 和 `output_formats` 分别列出两类格式，`format_capabilities` 列出计算格式的实际编码及位宽。

[INT64 移除后的架构评审与测量](docs/review/INT64_CORE_REMOVAL.md)

[PE S2 时序平衡实验与验证](docs/review/PE_S2_TIMING_BALANCE.md)

[四级 Streaming PE 与签核门槛](docs/review/PE_FOUR_STAGE.md)

## 配置与本机准备

架构约束位于 `configs/architecture.properties`，工艺选择位于 `configs/technology.properties`，八个 PVT 及金属栈位于 `configs/tsmc7.json`。Chisel 与 Python 校验同一个架构身份，拒绝改变两级流水、16 上下文及三个固定时钟目标。

本机私有交付位于 `/opt/pdk/TSMC7`；Synopsys 环境位于 `/opt/synopsys/synopsys_env.sh`。工具可执行文件由流程固定选择。库、模型、许可证与物理产物保留在忽略目录；仓库仅记录配置、脚本和视图哈希。

```bash
cd /home/baiyinhe/starVLA/hardware/simd_systolic
source .deps/env.sh
make prepare-tsmc7
python3 scripts/export_tsmc7_identity.py
```

准备脚本只提取选定视图，并生成八个角的原生 SRAM。缺少视图或许可证时会失败，不能用行为数组代替原生宏通过验收。Library Compiler 的退出崩溃已保留日志；SRAM DB 使用 DC 正式支持的 `enable_write_lib_mode` 转换。标准单元与 SRAM 分别组建并校验 NDM。

## 功能构建

N7 默认使用 VCS，固定 `-full64 -debug_access+all`。后一个选项由动态 F2 回归验证为本机 VCS 的必要设置。VCS 与 Verilator 复用相同 C++ 激励、DRAMSim3 和日志协议；有效输出包含 X/Z 会失败。

```bash
python3 scripts/build.py --kind gemm --stages 2 --rows 8 --simulator vcs
python3 scripts/check_descriptor.py --rows 8 --cols 8 --dram --smoke \
  --build-dir .build/gemm_2_8x8_vcs
python3 scripts/build.py --kind gemm --stages 2 --rows 8 --simulator verilator --hierarchical --sim-threads 4
python3 scripts/check_native_sram.py
make check
```

RTL 功能仿真有意关闭供应商模型的时序检查；SDF 门级模式会开启时序检查并使用真实延迟。两种结果不会混为时序证据。`--build-dir` 可明确指定任一后端；默认路径遵循当前工艺。

## 顺序验收

```bash
make verify-tsmc7
make synth-tsmc7
make pnr-tsmc7
make sta-tsmc7
make gls-tsmc7
# 或者顺序执行全部阶段：make tsmc7
```

`BASELINE` 指向已通过的迁移前 `acceptance.json`，默认是本机 `artifacts/tsmc7_migration/baseline_qualified/acceptance.json`；`TSMC7_OUT` 可选择独立输出目录。每个入口检查前置证据、源码及日志哈希。`migration-check` 只运行当前工艺的完整功能回归，不能代替物理验收。

综合保留全部运行时格式和接口。阵列内相同的 streaming PE 可复用已等价证明的映射结果；复用前逐项核对 RTL、头文件、工艺库和检查点身份。ALU、普通 PE、2×2 GEMM、完整 8×8 GEMM 各自保留综合与等价报告。

布局使用 40% 初始标准单元利用率，保留 floorplan、placed、CTS、初始布线和最终布线检查点。StarRC 在所需温度下提取五种 RC 角，PrimeTime 检查八个 PVT 与 RC 的组合。CDC 约束从工具内的实际寄存器和引脚生成，保留两级同步器、Gray 最大延迟及偏斜检查。

A/B/C/汇总区分别使用 2/4/2/8 个宏。部分字节写由原有银行控制器执行原子读改写；控制复位不清空 SRAM。GemmDescriptor、DMA、Scratch、结果格式及数值语义保持不变。

历史 ASAP7、HF8/HF12、Nangate45 及研究 SRAM 文件保留为参考，详见 [历史 README](docs/legacy/README_ASAP7.md) 和 [ASAP7 记录](MIGRATION_ASAP7.md)。它们不参与 N7 验收。块级交付不包含整芯片 IO/封装、DFT、完整 Calibre DRC/LVS 或 IR/EM 签核。
