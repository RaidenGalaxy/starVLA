"""Source anchors for the arithmetic and control dependencies rendered in the SVG."""
from .structure import INTEGER_RTL as ALU, FP_RTL as FP, PREFIX_RTL as PREFIX, source

PE = 'src/main/scala/simd/Array.scala'
WRAPPER = 'rtl/SimdFpF2.sv'

# Each key is attached to the drawing, rather than inferred from the label or
# line geometry. These anchors support logical dependencies, not wire routes.
RULES = {
    'input': [(PE,'raw.a:=io.in.bits.a;raw.b:=io.in.bits.b'), (PE,'raw.mask:=io.in.bits.mask;raw.ctx:=io.in.bits.ctx')],
    'context': [(PE,'raw.acc:=Mux(io.in.bits.clear || !initialized')],
    'pending': [(PE,'pending(issueContext):=true.B'), (PE,'initialized(i):=true.B;pending(i):=false.B')],
    'valid': [(ALU,'valid(0):=io.in.fire; for(i<-1 until cfg.stages) valid(i):=valid(i-1)')],
    'metadata': [(ALU,'val q=Pipes.delay(io.in.bits,cfg.stages,ce)'), (ALU,'computed.bits.ctx:=q.ctx;computed.bits.tag:=q.tag')],
    'int_operands': [(ALU,'val active=io.in.bits.fmt===f.U && io.in.bits.mask(lane)'),
                     (ALU,'val a=Mux(active,if(streaming)'),(ALU,'val b=Mux(active,io.in.bits.b')],
    'int_mul': [(ALU,'RegEnable(a*b,ce),RegEnable(acc,ce)')],
    'int_acc': [(ALU,'prod.pad(aw+1)+old.pad(aw+1)'), (ALU,'val reg=RegEnable(full.asUInt,ce)')],
    'int_mask': [(ALU,'val masked=if(cfg.stages==2)Mux(q.mask(lane)'),
                 (ALU,'(result(aw)^result(aw-1))')],
    'fp32_input': [(ALU,'object ExpandFloat {'), (ALU,'MuxLookup(fmt,x(31,0))(Seq('),
                   (ALU,'val fps=(0 until 16).map')],
    'fp64_input': [(ALU,'val active64=io.in.bits.fmt===10.U'), (ALU,'d.io.a:=(if(predecodedFloat)')],
    'fp_c_input': [(ALU,'u.io.c:=(if(predecodedFloat)'),(ALU,'d.io.c:=(if(predecodedFloat)')],
    'fp_class': [(FP,') i_class_inputs ('), (FP,'operand_c = inp_pipe_operands_q[NUM_INP_REGS][2]')],
    'fp_product': [(FP,'assign mantissa_a ='),(FP,'assign mantissa_b ='),(FP,'assign product = mantissa_a * mantissa_b;')],
    'fp_shift': [(FP,'assign product_shifted = product << 2;')],
    'fp_align': [(FP,'assign exponent_difference ='),(FP,'begin : addend_shift_amount'),
                 (FP,'assign {addend_after_shift, addend_sticky_bits}'),
                 (FP,'assign sticky_before_add     =')],
    'fp_addend': [(FP,'assign addend_shifted  ='),(FP,'assign inject_carry_in ='),
                   (FP,')) negative_sum(')],
    'fp_sum': [(FP,')) positive_sum('), (FP,')) negative_sum(')],
    'fp_sum_select': [(FP,'? sum_neg : sum_pos;'), (FP,'assign final_sign = (effective_subtraction')],
    'fp_prefix': [(PREFIX,'assign p[0]=a^b;'),(PREFIX,'assign g[0]=a&b;'),
                  (PREFIX,'assign g[s+1][i]=g[s][i]|'),(PREFIX,'assign p[s+1][i]=p[s][i]&p')],
    'fp_sum_bits': [(PREFIX,'assign result[i]=p[0][i]^'), (PREFIX,'assign result[W]=g[L][W-1]')],
    'fp_mid': [(FP,'mid_pipe_sum_q[i+1],'),(FP,'mid_pipe_final_sign_q[i+1],'),
               (FP,'mid_pipe_sticky_q[i+1],')],
    'fp_special': [(FP,'begin : special_cases'),(FP,'mid_pipe_res_is_spec_q[i+1],'),
                   (FP,'mid_pipe_spec_res_q[i+1],'),(FP,'mid_pipe_spec_stat_q[i+1],')],
    'fp_special_mux': [(FP,'assign result_d = result_is_special_q'),(FP,'assign status_d = result_is_special_q')],
    'fp_lzc': [(FP,'assign sum_lower = sum_q'),(FP,') i_lzc ('),('rtl/lzc.sv','assign present[i]=present[2*i]')],
    'fp_norm': [(FP,'begin : norm_shift_amount'), (FP,'assign sum_shifted       ='),
                (FP,'begin : small_norm'),(FP,'assign sticky_after_norm =')],
    'fp_round': [(FP,'assign pre_round_abs      ='),(FP,'assign round_sticky_bits  ='),
                 (FP,"2'b10: round_up = abs_value_i[0];"),(FP,'SimdPrefixAdd #(.W(AbsWidth)) increment')],
    'fp_regular': [(FP,'assign regular_result    ='),(FP,'assign regular_status.NX =')],
    'fp_result_reg': [(WRAPPER,'module SimdFpF232('),(WRAPPER,'module SimdFpF264(')],
    'result': [(ALU,'if(cfg.stages==2)computed.bits.data:=Mux(integer'),
               (ALU,'computed.bits.flags:=Mux(integer'), (ALU,'computed.bits.overflow:=Mux(integer')],
    'write_mux': [(PE,'writeBack:=io.out.bits;commitFire:=io.out.fire'),
                  (PE,'val writeContext=if(cfg.commitStages==0)UIntToOH'),
                  (PE,'when(io.seed.valid){accum(io.seed.bits.ctx):=io.seed.bits.data}')],
    'commit': [(PE,'when(commitFire && writeContext(i)) {accum(i):=writeBack.data}'),
               (PE,'flags(i):=flags(i)|writeBack.flags'),(PE,'initialized(i):=true.B;pending(i):=false.B')],
    'seed': [(PE,'when(io.seed.valid){accum(io.seed.bits.ctx):=io.seed.bits.data}'),
             (PE,'flags(seedContext):=seedFlags')],
}

MODULE_RULE = {
    'input':'input', 'context':'context', 'pending':'pending', 's1_valid':'metadata',
    's2_valid':'metadata', 'valid_wire':'valid', 'int_mul':'int_mul', 'int_add':'int_acc',
    'fp_product':'fp_product', 'fp_input_wire':'fp_class', 'fp_class':'fp_class',
    'fp_c_input':'fp_c_input', 'fp_align':'fp_align', 'fp_sum':'fp_sum',
    'fp_sum_select':'fp_sum_select', 'fp_lzc':'fp_lzc', 'fp_norm':'fp_norm',
    'fp_round':'fp_round', 'fp_special':'fp_special', 'fp_special_reg':'fp_special',
    'fp_round_select':'fp_special_mux', 'result':'result', 'write_mux':'write_mux',
    'commit':'commit', 'feedback':'context', 'seed':'seed',
}


def catalogue(root):
    return {rule: [source(root,*ref) for ref in refs] for rule, refs in RULES.items()}


def snapshot(root, netlist, model, groups):
    import json
    from simd_eval.technology import digest
    from .probes import index

    folder = netlist.parent
    identity = json.loads((folder/'build_identity.json').read_text())
    if (identity.get('stages') != 2 or not identity.get('streaming_pe')
            or identity['mapped_outputs'].get(str(netlist)) != digest(netlist)):
        raise ValueError('Diagram evidence requires the qualified F2 streaming netlist')
    names = ('SimdPE.sv','SimdAlu.sv','SimdFpF2.sv','SimdFpF2Core.sv','PrefixAdd.sv','lzc.sv',
             'fpnew_classifier.sv')
    rtl_hashes = {}
    for name in names:
        relative = 'inputs/'+name
        checksum = digest(folder/relative)
        if identity['source_files'][relative] != checksum:
            raise ValueError(f'Changed build input: {name}')
        rtl = root/'rtl'/name
        if rtl.is_file() and digest(rtl) != checksum:
            raise ValueError(f'Drawn RTL differs from synthesized source: {name}')
        rtl_hashes[relative] = checksum

    _, instances = index(netlist)
    alu = instances['SimdAlu']
    valid_q = alu['valid_0_reg'][1]['Q']
    valid_d = alu['valid_1_reg'][1]['D']
    if valid_q != valid_d:
        raise ValueError('Expected direct valid register connection')
    shared_c = alu['pieces_old_16_reg_0_'][1]['Q']
    for fmt in ('I4','I8','I16','I32','I64'):
        if shared_c not in groups[fmt]['accumulation']['nodes'][0]['nets'].values():
            raise ValueError(f'{fmt} representative carry gate no longer shares the mapped C[0]')
    actual = {}
    for fmt in ('FP32','FP64'):
        core = instances[groups[fmt]['module']]
        names = ('i_class_inputs','positive_sum','negative_sum','i_lzc','i_fpnew_rounding',
                 'mid_pipe_sum_q_reg_1__0_','mid_pipe_res_is_spec_q_reg_1_',
                 'mid_pipe_spec_stat_q_reg_1__NV_')
        actual[fmt] = {name:core[name][0] for name in names}
    return dict(
        build_rtl_sha256=identity['rtl_sha256'], netlist=str(netlist), netlist_sha256=digest(netlist),
        library_sha256=digest(model), verified_build_inputs=rtl_hashes,
        supported_formats=identity['formats'], lane=0, modules=MODULE_RULE, rules=catalogue(root),
        mapped_checks=dict(valid_wire=dict(driver='alu/valid_0_reg/Q', receiver='alu/valid_1_reg/D',net=valid_q),
                           integer_c_low_bit=shared_c, fp_core_instances=actual),
    )
