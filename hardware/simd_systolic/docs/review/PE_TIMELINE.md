# TSMC N7 SIMD PE 微架构与 cycle 时间轴

在 `artifacts/pe_timeline/deliverables/` 打开 `index.html`。查看器内嵌所有场景，支持本地文件和离线浏览。默认选择 INT8、M×N×K = 8×128×16、PE(0,0)、lane 0。选择 PE、上下文或事务后，两幅图使用同一个实例 ID。模块可选中同名甘特行，甘特条可反向选中模块和事务。

- `modules.json` 是共享模块和数据连接清单。布局参照 Rout 与 Tine 的《Ten-Four》Fig. 2。S1、S2 边界及反馈路径来自本工程的 F2 RTL。
- `runs/` 包含 29 份独立场景 JSON。阵列侧覆盖五种精度的同工作量 GEMM 和满载 tile。INT4 的两种形状一致，共用一次运行。独立 PE 侧覆盖五种精度的 MUL、ADD、MAC、16 上下文轮转和同上下文相关等待，另有背压、屏蔽、数值边界与复位用例。
- `timeline.schema.json` 定义场景文件。`default_view.json` 展开默认视图的实例 ID、连线与区间。查看器的“视图 JSON”按钮可导出当前选择。
- `pe_microarchitecture.svg` 和 `pe_cycle_gantt.svg` 是默认场景的矢量图。查看器可另存任意选择下的两张 SVG。
- `verification.json` 和 `viewer_verification.json` 记录仿真及浏览器检查。原始 VCD、输入、追踪开关日志和 VCS 复核日志位于 `artifacts/pe_timeline/observation/`。

## 时间口径

周期按核心上升沿编号。一次请求可能在同一个边沿的前采样被接受，并在后采样捕获到 S1。S2 捕获和结果可见取后采样，状态提交取输出握手的前采样。普通流水下，接受到提交是两个边沿间隔。独立 PE 有背压时，驻留和提交的间隔由波形决定。

空心圆把乘法器、加法器、扩展和规格化等组合模块定位到相关捕获沿。模块传播延迟字段留空，由带布线寄生的物理 STA 提供。实色区间记录级有效位的驻留，橙色区间显示等待或保持。全加器等位级实现属于综合网表粒度，RTL 中的 `*`、`+` 归入其所在的组合模块。模块多事务驻留用区间并集计算。

独立 PE 的 INT8 同上下文用例中，第二笔请求在 cycle 5 提出，7 接受，9 提交。INT8 背压用例的首笔在 cycle 4 接受，5 结果可见，69 提交。查看器在发生输入等待时同时显示「提出 → 提交」和「RTL 接受 → 提交」。

场景数据按 PE 保存一次事务记录，包含完整的 A、B、C、结果、格式、mask 和边沿事件。模块清单按 lane 和 PE 实例投影。图中模块、甘特行和导出的区间都使用 `<variant>/<row,col>/<lane-or-*>/<module-key>`。同一份 JSON 的 `evidence` 记录信号路径、源码、构建和原始文件的哈希。

GEMM 使用固定的外部存储 BFM 和原生 N7 SRAM 模型。任务总 cycle 包括数据搬运、调度和写回。1 GHz 核心时钟与 500 MHz 存储时钟是配置目标。两图的证据层级为 N7 RTL 仿真。

## 复现

在 `hardware/simd_systolic` 执行以下命令。默认使用 `n7_validation_v5` 中通过验证的 VCS 构建。打包脚本核对两种仿真器的生成 RTL 哈希，并核对用于绘图的设计源码与冻结源码。

```bash
source .deps/env.sh
python3 scripts/build.py --kind pe --simulator verilator --hierarchical --pe-timeline --label timeline -j 12
python3 scripts/build.py --kind gemm --stages 2 --rows 8 --cols 8 --simulator verilator \
  --hierarchical --pe-timeline --label timeline_stage -j 24
python3 scripts/build_pe_timeline.py --jobs 5
```

如果需要重建 VCS 对照，运行 `scripts/build.py` 的 `pe` 和 `gemm` 构建，指定 `--simulator vcs --label timeline`，GEMM 使用 `--rows 8 --cols 8`。将生成的两个目录分别传给 `build_pe_timeline.py --pe-vcs` 和 `--gemm-vcs`。已有波形时，使用 `--reuse-runs` 重新校验哈希、解析并打包。

浏览器验收脚本连接本机 geckodriver，覆盖 64 个 PE、五种精度、双向联动、键盘选择、屏蔽与旁路、背压、复位和 SVG 导出。

```bash
geckodriver --host 127.0.0.1 --port 4444
```

在另一终端执行：

```bash
python3 scripts/pe_timeline/check_viewer.py artifacts/pe_timeline/deliverables
```
