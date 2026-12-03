# TSMC7 streaming PE 综合后时序

共享算术版使用同一入口。将 `--snapshot` 指向共享版 streaming PE 的 DC 综合目录，并将 `--array-inputs` 指向同一版阵列 RTL 输入快照。报告 `index.html` 按角列出 S1 共享局部和及浮点元数据、S2 整数及浮点结果寄存器组的 setup/hold WNS 和 TNS。每组链接到对应的 PrimeTime 路径，`shared_timing.json` 记录网表身份、共享实例及真实 D 引脚。

同一库和 1 ns 约束下的面积与分级时序对照由 `scripts/compare_pe_arithmetic.py` 生成。输入依次为原独立通路、仅移除核心 FP64、共享算术三个 streaming PE 综合快照。报告包含每版总面积、ALU 面积、各级 WNS/TNS 及网表身份。

## 原独立通路的历史波形

打开 `artifacts/pe_synth_timing/deliverables/index.html`。默认是 TT25 下 INT8 同上下文反馈的第二笔 MAC。微架构图同时展示红色整数通路、黄色 FP32 和 FP64 通路，并用灰色横条标记寄存器边界。点击其他通路的节点会切换到该通路的波形。默认微架构 SVG 和 cycle 对齐 SVG 位于同目录。

## 证据范围

输入是通过 DC 综合及 Formality 等价的 `pe1_streaming`，其生成的 PE、ALU 及 FMA RTL 与 8×8 仿真快照相符。PrimeTime 使用真实 N7 库和原 1 ns SDC，沿用综合的 ZeroWireload 模型和理想时钟。VCS 对同一份网表回标完整 SDF 并启用时序检查。三份波形分别来自 TT25 最大片段延迟列、最差 setup 的 ssn40 最大列、最差 hold 的 ffn40 最小列。这里的波形包含标准单元延迟，布线寄生及阵列时钟树仍待后续物理实现。

每角运行 INT4、INT8、INT16、FP4 E2M1、FP8 E5M2、FP16 和 FP64。每格式覆盖定向单笔、连续独立上下文、同上下文反馈及 lane 屏蔽，共 28 个场景、70 笔 MAC。原始输入和期望值分别保存在 `vectors.txt` 与 `cases.json`。Python 数值参考核对结果、异常、溢出和上下文 0 的读回。探针细节集中在 lane 0 与上下文 0，数值核对覆盖结果总线中的全部 lane。

## 怎样看图

- 上方标记提供实际 S1、S2 和写回寄存器的核心捕获边沿，ps 轴相对本笔输入驱动时间。
- 组合段从所列输入的首次翻转到观测窗内输出最后一次翻转。该值来自具体激励，多个输出可能有毛刺，综合保留的入口、使能和结果选择会贡献延迟。不能相加各段观测到的范围来推算 STA 裕量。
- 寄存器按实际时钟端到 Q 的翻转计算 clock-to-Q。连线比较同一位或同一操作数两端的匹配翻转。ZeroWireload 下匹配到的零延迟值仅表示该模型。未翻转、综合后没有独立端点或无法配对的项目保留空值。
- 时序违例按 VCS 检查时间绑定到事务窗口。流水重叠时同一违例可能在多笔诊断视图中出现，汇总按原始日志事件去重计数。较长时钟周期不能修复 hold 违例，因此本次只报告 1 ns 的诊断结果。

八个库角均有负 hold 裕量。TT25 与 ffn40 的 70 笔数值匹配，说明测试激励在对应回放中未暴露错误，仍不足以通过 STA。ssn40 观测到 593 条时序违例，32/70 笔结果通过数值核对，8/28 个场景的上下文读回与参考一致。

回标日志中三组均为零 SDF 错误。保留了非简单连线的 VCS 警告与少量负恢复/移除约束警告。PrimeTime 导出日志也记录了对负 setup/hold 组合的表示调整。需以 PrimeTime 静态路径报告判断裕量。校验器另用已知 valid 寄存器的正 clock-to-Q 和 Q→D 零线延迟核对三组波形，防止把无回标波形当作带延迟结果。

## 复现

从 `hardware/simd_systolic` 执行：

```bash
python3 -B scripts/build_pe_synth_timing.py --jobs 3 \
  --source-root artifacts/shared_arithmetic/baseline/sources
```

`--reuse-sta` 复用通过身份核验的 PrimeTime 报告和 SDF。已有同版 VCS 波形时，`--render-only` 重新采集时间戳和生成查看器。原始波形位于 `waveforms/{tt25,ssn40,ffn40}/wave.vcd`。每角的 STA 路径、SDF、编译回标日志、仿真日志和逐笔 JSON 分别位于 `sta/`、`vcs_builds/`、`waveforms/` 与 `deliverables/`。

如需复现 SVG 导出和交互测试，启动本机 geckodriver，再运行：

```bash
python3 -B scripts/pe_timing/check_viewer.py artifacts/pe_synth_timing/deliverables
```
