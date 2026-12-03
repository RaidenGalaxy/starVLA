#!/usr/bin/env python3
"""Draw the four-stage streaming PE using its actual RTL boundaries."""
import argparse
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pe_timing.render_shared_architecture import ALU, ARITH, FP, PE, ROOT, SHARED, Diagram, legend


def diagram(source_root=ROOT, profile="four_stage"):
    csa = profile == "four_stage_csa"
    early = profile == "four_stage_norm"
    d = Diagram(source_root)
    title = "TSMC N7 · 四级 Streaming PE"
    if csa:
        title += " · E1 捕获 CSA 两行"
    if early:
        title += " · E2 捕获规格化控制"
    d.root.find("title").text = title
    d.text(40, 43, title, 28, 720)

    for y, label in ((130, "S1 · 输入到 E1"), (497, "S2 · E1 到 E2"),
                     (742, "S3 · E2 到 E3"), (1010, "S4 · E3 到 E4")):
        d.text(42, y, label, 16, 730)
    for y in (418, 663, 930, 1140):
        d.rail(y)

    paths = [
        ("M 428 105 V 136 H 262 V 161","data"), ("M 698 105 V 136 H 953 V 161","data"),
        ("M 170 215 V 236 H 95 V 418","control"), ("M 982 215 V 247","data"),
        ("M 754 86 H 858","control"), ("M 969 105 V 145 H 1044 V 161","data"),
        ("M 860 105 V 112 H 27 V 307 H 149","data"),
        ("M 670 105 V 136 H 532 V 161","data"), ("M 426 185 H 451","data"),
        ("M 846 190 H 615","data"), ("M 531 215 V 229","data"),
        ("M 952 302 V 333 H 671","data"),
        ("M 311 307 H 351 V 338 H 425","data"), ("M 531 360 V 377","data"),
        ("M 1042 301 V 418","data"), ("M 531 406 V 418","data"),
        ("M 211 462 V 663","control"), ("M 531 462 V 498","data"),
        ("M 531 551 V 570","data"), ("M 420 598 H 332 V 663","data"),
        ("M 671 598 H 732 V 577 H 770","data"), ("M 944 462 V 553","data"),
        ("M 671 610 H 744 V 639 H 794 V 663","data"),
        ("M 930 607 V 663","data"), ("M 197 707 V 895 H 297","control"),
        ("M 329 707 V 752","data"), ("M 329 803 V 850 H 405 V 877","data"),
        ("M 917 707 V 749","data"), ("M 917 803 V 817","data"),
        ("M 917 864 V 877 H 679","data"), ("M 481 906 V 930","data"),
        ("M 741 707 V 895 H 679","control"),
        ("M 496 974 V 1022","data"), ("M 855 974 V 1030","control"),
        ("M 855 1091 V 1109 H 609 V 1140","control"), ("M 496 1087 V 1140","data"),
        ("M 291 1120 H 308 V 1140","control"),
        ("M 670 952 H 689 V 995 H 1053","data"),
    ]
    for path, style in paths:
        d.route(path,style)
    d.route("M 531 283 V 308",cycle_id="row_select")
    d.route("M 862 187 H 824 V 397 H 919 V 418","bypass",cycle_id="fp_special")
    d.route("M 916 707 H 1136 V 838 H 1047","bypass",cycle_id="fp_select")
    d.route("M 528 1184 V 1215 H 1149 V 84 H 1139",cycle_id="feedback")

    boxes = [
        (290,62,464,43,("A / B 各 64 位 · fmt / mask / ctx / clear",),"plain",PE,"raw.a:=io.in.bits.a","input"),
        (858,62,281,43,("按字选择 C · 合入 initialized / clear",),"plain",PE,"val readSelect=UIntToOH","context"),
        (157,161,269,54,("整数取片、符号扩展","A 广播、B 按 lane 取片"),"int",SHARED,"def intOperand","int_ab"),
        (451,161,164,54,("乘数按格式选择",),"plain",SHARED,"def multiplicand","operand_select"),
        (846,161,281,54,("FP32 扩展、分类与解包","24 位尾数 · 特殊值旁路"),"fp",FP,"assign mantissa_a","fp_prepare"),
        (417,229,232,54,("共享 radix-4 Booth 乘积","压缩为两条乘积行"),"arithmetic",ARITH,"module SimdSharedProduct","product"),
        (841,247,286,55,("对齐 FP32 C · 汇集 sticky","生成 cin 和有效减法标记"),"fp",FP,"assign inject_carry_in","fp_align"),
        (149,279,162,55,("整数 C 符号扩展",),"int",SHARED,"val acc=pick","int_c"),
        (425,308,246,52,("选行 · 共享 3:2 CSA", "两条乘积行和一条 C 行"),"arithmetic",ARITH,"ROWS(ROWS)) reduce","accumulate"),
        (414,377,233,29,("CSA 两行" if csa else "8 位块内和 · G/P · 首位候选",),
         "arithmetic",ARITH,"left <= reduced_left" if csa else "wire [B:0] sum0","local_sum"),
        (90,418,223,44,("E1 请求 / 原 C / valid",),"register",ALU,"val q=if(fourStage)","s1_request"),
        (399,418,269,44,("E1 CSA 两行" if csa else "E1 块内和 / G/P / 首位候选",),
         "register",ARITH,"left <= reduced_left" if csa else "low0_q <= sum0","s1_shared"),
        (792,418,335,44,("E1 FP 指数、符号、sticky、特殊值",),"register",FP,"sticky_before_add_q <= ","s1_fp"),
        (420,498,251,53,("共享块间并行前缀","块内和 / G/P → 跨块进位" if csa else "按 G/P 解析跨块进位"),"arithmetic",ARITH,"assign g[level][k] = g[level-1][k] |","prefix"),
        (420,570,251,56,("重建共享和 / 判定反向幅值","整数取和 · FP 以幅值低 76 位规格化"),"arithmetic",ARITH,"assign reverse_magnitude","sum_select"),
        (770,553,327,54,("精确前导零计数及移位量预计算" if early else "精确前导零计数",
         "6 位计数 / 零标记 · 选择幅值方向"),"fp",ARITH,"assign lzc_zeroes =","leading"),
        (91,663,150,44,("E2 请求与 valid",),"register",ALU,"val secondEnable","s2_request"),
        (250,663,176,44,("E2 整数和",),"register",SHARED,"if(streaming) RegEnable(sum.io.sum","s2_int"),
        (743,663,384,44,("E2 FP 幅值 / 移位量 / 指数及状态" if early else "E2 FP 幅值 / 首位 / 指数及状态",),
         "register",FP,"finish <= ready_to_finish","s2_fp"),
        (248,752,162,51,("整数溢出检测",),"int",SHARED,"result(aw)^result(aw-1)","int_overflow"),
        (787,749,260,54,("FP 宽尾数移位和指数修正","更新 sticky 与舍入输入"),"fp",FP,"assign sum_shifted","normalize"),
        (787,817,260,47,("RNE 与特殊值选择",),"fp",FP,"assign rounded_abs","round"),
        (297,877,382,29,("按格式打包 · 掩码合并 · 汇总 flags",),"plain",ALU,"packed.data:=Mux","result"),
        (320,930,352,44,("E3 512 位结果 / flags / overflow",),"register",ALU,"val e3Result=RegEnable","s3_result"),
        (718,930,273,44,("E3 valid / ctx 独热写地址",),"register",ALU,"val e3WriteSelect=RegEnable","s3_control"),
        (350,1022,291,65,("写回上下文 C","按已译码 ctx 写入"),"plain",PE,"accum(i):=writeBack.data","writeback"),
        (718,1030,275,61,("更新 sticky flags / initialized","释放 pending"),"plain",PE,"flags(i):=flags(i)|writeBack.flags","status"),
        (124,1028,145,49,("pending","发射置位 · 提交释放"),"register",PE,"pending(issueContext):=true.B","pending"),
        (80,1105,211,30,("seed / ctx",),"plain",PE,"when(io.seed.valid){accum","seed"),
        (309,1140,630,44,("E4 上下文状态库 · 16 × 512 位 C · sticky flags · pending",),"register",PE,"val accum=Reg(Vec","commit"),
    ]
    for x,y,w,h,lines,style,source,anchor,key in boxes:
        d.box(x,y,w,h,lines,style,rule=(source,anchor),cycle_id=key)
    d.text(1031,1210,"E4 → E5 C 反馈",12,650)
    d.text(1049,1012,"外部结果 / 状态",12,650,anchor="middle")
    d.text(40,1242,"仅绘一套 lane 算术通路 · RTL 结构 · E1 接受，E4 提交，同 ctx 发射间隔四拍",12)
    legend(d)
    return d.root


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--profile",choices=("four_stage","four_stage_csa","four_stage_norm"),default="four_stage")
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/"pe_microarchitecture.svg"
    svg=diagram(profile=args.profile)
    ET.indent(svg)
    ET.ElementTree(svg).write(path,encoding="utf-8",xml_declaration=True)
    print(path)
