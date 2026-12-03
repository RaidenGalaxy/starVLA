# Qwen、InfiniteVL 至 Wan 的研究证据索引

研究问题从“哪种量化方法能保住任务质量”推进到“错误最先出在哪里、如何被下游放大、固定预算应保留哪些层”。Wan 为第三个问题增加了视频扩散的时间步维度。

| 阶段 | 主要证据 | 复现口径与限制 |
|---|---|---|
| Qwen 3B 方法筛选 | 四任务确认中，W4A16 的 SqueezeLLM 与 MBQ 均分 71.46、71.37，参考 73.34。按该轮工程规则，SqueezeLLM 为首选。W3 的平均分与最差任务保留率给出的排序不同。 | 每数据集 256 条。早期 64 样本筛选单列，三种 W3 配置均未达到这轮可用门槛。 [确认报告](../../outputs/vlm_quant_benchmark/top3_protocol_v4/summary/report_zh.md) |
| VG-QIG-MBQ | W3A16 的 QA 均分从 66.37 升至 68.44，W4A8 提高 2.00 分。W2A16 局部块损失下降，256 条生成的 Exact 为 0%，答案 NLL 9.4846。 | 四个数据集各 64 条，有均匀加权对照。W2 的 MBQ 对照未完成。 [QIG 方案](../vlm_quant_benchmark/VG_QIG_MBQ.md) · [同协议汇总](../../docs/quantization_summary_20261026/Qwen_InfiniteVL_量化实验_口头汇报精简版.md#3-qwenqig-相对-mbq-的改善) · [W2 结果](../../outputs/vlm_quant_benchmark/vg_qig_mbq_v1/W2A16_QIG_RESULT_SUMMARY.md) |
| InfiniteVL 与 Qwen 3B 的 FFN 干预 | W4 FFN-only RTN 的答案 NLL 相对各自参考增加 54.84%、6.20%。W3 的主要瓶颈在两个检查点的 `layers.1.mlp.gate_proj`（零起始第 1 层）。仅把该 gate 升至 W4，32 样本上从全 W3 的 11.30、10.46 恢复到 0.90、0.80。 | W3 为 screen32 干预；W4 幅度恢复经过 192 条历史样本重新推理。GDN 写入与状态干预属于探索，单一根因尚未确定。 [因果干预摘要](../../outputs/ffn_quant_rootcause_v1/report/conclusions_zh.md) |
| W4 覆盖率与层分配 | 旧任务中 NLL 与覆盖率整体正相关。加入 Qwen 7B、ChartQA 和 GQA 后，InfiniteVL 的全 W4 ΔNLL 在 ChartQA 为 +0.474，在 GQA 为 −3.467。GQA 的小样本生成 QA 与参考持平。 | 端点、曲线趋势、等覆盖率分配效应分别判读，按图像配对和分任务汇报。 [初始覆盖率](../../outputs/ffn_quant_compression_v1/report/summary_zh.md) · [三模型联合分析](../../outputs/ffn_quant_cross_experiment_comparison_v1/comparison_zh.md) |
| W3/W4 排序迁移 | 六任务里 Qwen 3B 的全 W3 端点均明显退化，7B 更依赖任务。独立 7B 复验中，历史 W4 排序在 50% W3 下的保护反转于 DocVQA 复现（+0.123 nats/token），GQA 未复现（−0.004）。DocVQA 在同预算下重新按 W3 排序挽回约 0.123。 | 六任务扫描含历史配对样本。独立复验使用新图像（GQA 192、DocVQA 128），两项任务的结论分开。 [六任务扫描](../../outputs/ffn_quant_w3_generalization_v1/report/report_zh.md) · [独立复验](../../outputs/ffn_quant_w3_rootcause_v1/report/report_zh.md) |
| Wan 跨架构检验 | 沿用 RTN、单层干预、恢复和同预算对照，分别测 FFN 投影、噪声位置和未来潜变量误差。 | 量化指标相对本模型原精度报告。整体架构、输入和训练目标均可能贡献跨模型差异。 [执行协议](README.md) |

## 工程与探索产物

- 截至 10 月 26 日的历史汇总覆盖 **15 个实验系列、2,290 个配置或批次、8,706 个数据集条目**，包含分批次复用和未完成记录。通过配置 ID 可追溯到源文件。该汇总的逐样本复核覆盖 362 个条件。11 月的覆盖率扩展、W3 扫描和独立复验采用上表对应报告。 [历史配置与指标口径](../../docs/quantization_summary_20261026/Qwen_InfiniteVL_量化QA_NLL汇总.md) · [独立核验](../../docs/quantization_summary_20261026/independent_verification.json)
- 早期全模型 AWQ、打包 INT4、流式反量化及 CPU 原生 W4A8 有单独的执行报告。联合量化和裁剪、动作敏感性及硬件结果各有独立协议。 [原生推理报告](../../outputs/native_model_quant/matrix/report.md) · [裁剪报告](../../outputs/vlm_quant_layer_pruning/QSHORTV_GENERATION_FRONTIER_REPORT_ZH.md) · [Qwen-OFT 确认](../../outputs/vla_layer_token_sensitivity/QWEN_OFT_HORIZON_GATE_REPORT_ZH.md)
