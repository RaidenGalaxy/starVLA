package simd

import chisel3._
import chisel3.util._

object Formats {
  val integerCodes=0 to 3
  val floatingCodes=5 to 9
  val computeCodes=integerCodes ++ floatingCodes
  val outputNames=Seq("I4","I8","I16","I32","I64","F4","F8","F16","BF16","F32","F64")
  private val outputWidths=Seq(4,8,16,32,64,4,8,16,16,32,64)
  val names=computeCodes.map(outputNames)
  val widths=computeCodes.map(code=>code->outputWidths(code)).toMap
  val accs=Map(0->32,1->32,2->48,3->80) ++ floatingCodes.map(_->32)
  def isInteger(f:UInt):Bool=f<=integerCodes.last.U
  def isFloating(f:UInt):Bool=f>=floatingCodes.head.U && f<=floatingCodes.last.U
  def computeValid(f:UInt):Bool=isInteger(f) || isFloating(f)
  def outputWidth(f:UInt):UInt=VecInit(outputWidths.map(_.U(7.W)))(f)
  def width(f:UInt):UInt = MuxLookup(f,0.U(7.W))(computeCodes.map(code=>code.U->widths(code).U))
  def lanes(f:UInt):UInt = MuxLookup(f,0.U(5.W))(computeCodes.map(code=>code.U->(64/widths(code)).U))
  def accumulatorBytes(f:UInt):UInt =
    MuxLookup(f,0.U(5.W))(computeCodes.map(code=>code.U->(accs(code)/8).U))
  private def widthMatches(f:UInt,w:Int):Bool=computeCodes.filter(widths(_)==w).map(code=>f===code.U).reduce(_||_)
  def mask(f:UInt):UInt = {
    val s4=widthMatches(f,4);val s8=s4||widthMatches(f,8)
    val s16=s8||widthMatches(f,16);val s32=s16||widthMatches(f,32)
    Cat(Fill(8,s4),Fill(4,s8),Fill(2,s16),Fill(2,s32))
  }
  def activeCount(bits:UInt,f:UInt,preserveTree:Boolean=false):UInt = {
    // Count each supported prefix before the precision choice. Precision
    // controls only a five-bit selector, not the population-count carry tree.
    Mux1H(Seq(4,8,16,32).map { w=>
      val count=LanePopulation.count(bits(64/w-1,0),preserveTree).pad(5)
      widthMatches(f,w)->count
    })
  }
}
class PopulationCount(n:Int) extends BlackBox {
  override def desiredName=s"SimdPopulationCount$n"
  val io=IO(new Bundle {val bits=Input(UInt(n.W));val count=Output(UInt(log2Ceil(n+1).W))})
}
object LanePopulation {
  def count(bits:UInt,preserveTree:Boolean):UInt = if(!preserveTree)PopCount(bits)else {
    require(Set(2,4,8,16).contains(bits.getWidth))
    val tree=Module(new PopulationCount(bits.getWidth));tree.io.bits:=bits;tree.io.count
  }
}
case class Config(stages:Int=2, rows:Int=8, cols:Int=8, contexts:Int=16, hop:Int=1,
    sramReadLatency:Int=Architecture.sramReadLatency, streamingPipeline:String="baseline") {
  require(Set("baseline","four_stage","four_stage_csa","four_stage_norm").contains(streamingPipeline))
  val fourStageStreaming:Boolean=streamingPipeline!="baseline"
  val commitStages:Int=if(stages==2)0 else 1
  val stateReadStages:Int=if(stages==2)0 else 2
  val auxiliaryInputStages:Int=if(stages==2)0 else 2
  val peReadLatency:Int=if(stages==2)0 else 2
  val arrayReadLatency:Int=if(stages==2)0 else peReadLatency+hop*log2Ceil(math.max(rows,cols))
  val seedWriteLatency:Int=if(stages==2)1 else 2
  val busyReleaseLatency:Int=if(stages==2)0 else 1
  // A context can be accepted on the clock after its response commits. HF
  // includes two operand-read registers and one commit register explicitly.
  val feedbackInterval:Int=if(stages==2)4 else stages+commitStages+stateReadStages+1
  val peResponseCredits:Int=if(stages==2)0 else stages+commitStages+stateReadStages
  require(stages==Architecture.stages, "only two-stage F2 arithmetic is supported")
  require(contexts>=feedbackInterval && isPow2(contexts))
  require(contexts==16,"the public context ID and state bank implement exactly 16 contexts")
  require(rows>0 && rows<=8 && cols>0 && cols<=8,"the implemented buffers and address fields support up to 8x8 PEs")
  require(Set(1,2).contains(hop))
  require(sramReadLatency==Architecture.sramReadLatency,"SRAM macro read latency is one memory clock")
}
class Request extends Bundle {
  val a=UInt(64.W); val b=UInt(64.W); val acc=UInt(512.W)
  val fmt=UInt(4.W); val op=UInt(3.W); val mask=UInt(16.W)
  val ctx=UInt(4.W); val tag=UInt(32.W)
}
class ExpandedFloating extends Bundle {
  val a=UInt(512.W);val b=UInt(512.W);val c=UInt(512.W)
}
class ExpandedSources extends Bundle { val a=UInt(512.W);val b=UInt(512.W) }
class PackedAReplicas extends BlackBox {
  override def desiredName="SimdPackedAReplicas"
  val io=IO(new Bundle {val clock=Input(Clock());val data=Input(UInt(32.W));val value=Output(UInt(512.W))})
}
class PreparedOperands extends Bundle {
  val request=new Request;val floating=new ExpandedFloating
}
class Response extends Bundle {
  val data=UInt(512.W); val flags=UInt(5.W); val overflow=UInt(16.W)
  val illegal=Bool(); val ctx=UInt(4.W); val tag=UInt(32.W)
}

/** Structure-preserving carry tree for wide HF arithmetic. */
class PrefixAdder(width:Int) extends BlackBox(Map("W"->width)) {
  override def desiredName="SimdPrefixAdd"
  val io=IO(new Bundle {
    val a=Input(UInt(width.W));val b=Input(UInt(width.W));val cin=Input(Bool())
    val result=Output(UInt((width+1).W))
  })
}
object FastCarry {
  def add(a:UInt,b:UInt,width:Int,cin:Bool=false.B):UInt = {
    val u=Module(new PrefixAdder(width))
    u.io.a:=a;u.io.b:=b;u.io.cin:=cin;u.io.result(width-1,0)
  }
  def negate(x:UInt,width:Int):UInt=add(~x,0.U,width,true.B)
}
class LeadingZeroCounter(width:Int) extends BlackBox(Map("WIDTH"->width,"MODE"->1)) {
  override def desiredName="lzc"
  val io=IO(new Bundle {
    val in_i=Input(UInt(width.W));val cnt_o=Output(UInt(math.max(1,log2Ceil(width)).W));val empty_o=Output(Bool())
  })
}
class ResultControlReplicas extends BlackBox {
  override def desiredName="SimdControlReplicas"
  val io=IO(new Bundle {
    val clock=Input(Clock());val data=Input(UInt(29.W));val value=Output(UInt(464.W))
  })
}
class ReadControlReplicas extends BlackBox {
  override def desiredName="SimdReadControlReplicas"
  val io=IO(new Bundle {
    val clock=Input(Clock());val data=Input(UInt(2.W));val value=Output(UInt(32.W))
  })
}
class BypassControlReplicas extends BlackBox {
  override def desiredName="SimdBypassControlReplicas"
  val io=IO(new Bundle {
    val clock=Input(Clock());val reset=Input(Bool());val data=Input(Bool());val value=Output(UInt(16.W))
  })
}
class OpControlRegister extends BlackBox {
  override def desiredName="SimdOpControlRegister"
  val io=IO(new Bundle {
    val clock=Input(Clock());val data=Input(UInt(3.W));val value=Output(UInt(3.W))
  })
}
class SourceFormatReplicas extends BlackBox {
  override def desiredName="SimdSourceFormatReplicas"
  val io=IO(new Bundle {val fmt=Input(UInt(4.W));val value=Output(UInt(176.W))})
}
class SourceOpReplicas extends BlackBox {
  override def desiredName="SimdSourceOpReplicas"
  val io=IO(new Bundle {val op=Input(UInt(3.W));val value=Output(UInt(128.W))})
}
class PreparationControlReplicas extends BlackBox {
  override def desiredName="SimdPreparationControlReplicas"
  val io=IO(new Bundle {
    val clock=Input(Clock());val fmt=Input(UInt(4.W));val op=Input(UInt(3.W));val value=Output(UInt(304.W))
  })
}
class ElasticPreparationControlReplicas extends BlackBox {
  override def desiredName="SimdElasticPreparationControlReplicas"
  val io=IO(new Bundle {
    val clock=Input(Clock());val enable=Input(Bool());val fmt=Input(UInt(4.W));val op=Input(UInt(3.W))
    val value=Output(UInt(304.W))
  })
}
class ResponseDataBank(depth:Int) extends BlackBox {
  override def desiredName=s"SimdResponseBank$depth"
  val io=IO(new Bundle {
    val clock=Input(Clock());val reset=Input(Bool());val write=Input(Bool());val ready=Input(Bool())
    val data=Input(UInt(32.W));val value=Output(UInt(32.W))
  })
}
class ValidReplicas extends BlackBox {
  override def desiredName="SimdValidReplicas"
  val io=IO(new Bundle {
    val clock=Input(Clock());val reset=Input(Bool());val data=Input(Bool());val value=Output(UInt(16.W))
  })
}

object Pipes {
  def delay[T <: Data](in:T, n:Int, ce:Bool):T = {
    (0 until n).foldLeft(in)((x,_)=>RegEnable(x,ce))
  }
  def compress(xs:Seq[UInt], target:Int, width:Int):Seq[UInt] = {
    var ns=xs
    while(ns.length>target) {
      ns=ns.grouped(3).flatMap {
        case Seq(a,b,c) => Seq((a^b^c)(width-1,0),(((a&b)|(a&c)|(b&c))<<1)(width-1,0))
        case rest => rest
      }.toSeq
    }
    ns
  }
  def product3(a:UInt,b:UInt,w:Int,ce:Bool):UInt = {
    val pp=(0 until w).map(i=>((a & Fill(w,b(i))).pad(2*w)<<i)(2*w-1,0))
    // Balance CSA logic depth across S2/S3: the old w/4 cut left six
    // compression levels in INT64's second stage, versus four in its first.
    val cut=Map(4->3,8->4,16->6,32->8,64->12).getOrElse(w,math.max(2,w/4))
    val s1=compress(pp,cut,2*w).map(x=>RegEnable(x,ce))
    val s2=compress(s1,2,2*w).map(x=>RegEnable(x,ce))
    RegEnable(FastCarry.add(s2(0),s2(1),2*w),ce)
  }
  def product4(a:UInt,b:UInt,w:Int,ce:Bool):UInt = {
    val pp=(0 until w).map(i=>((a & Fill(w,b(i))).pad(2*w)<<i)(2*w-1,0))
    // HF12 spends one of its former output delay registers inside the CSA
    // tree. INT64 now has 3/4/3 compressor levels, rather than 5/5.
    val cuts=Map(4->(3,2),8->(6,3),16->(8,4),32->(12,4),64->(22,6))(w)
    val s1=compress(pp,cuts._1,2*w).map(x=>RegEnable(x,ce))
    val s2=compress(s1,cuts._2,2*w).map(x=>RegEnable(x,ce))
    val s3=compress(s2,2,2*w).map(x=>RegEnable(x,ce))
    RegEnable(FastCarry.add(s3(0),s3(1),2*w),ce)
  }
}

/** Exact source expansion. The FMA performs the only result rounding. */
object ExpandFloat {
  def ieee(x:UInt,e:Int,m:Int):UInt = {
    val sign=x(e+m); val exp=x(e+m-1,m); val frac=x(m-1,0)
    // Source expansion was an extracted input critical path: priority
    // encode -> increment/subtract -> variable shift. Each subnormal's
    // leading position instead selects constant exponent and fixed wiring.
    // The mutually exclusive terms preserve every source bit, including
    // signaling-NaN payloads; no rounding occurs here.
    val base=127-((1<<(e-1))-1)
    val subnormal=Mux1H((0 until m).map {position=>
      val leading=frac(position) && (if(position==m-1)true.B else !frac(m-1,position+1).orR)
      val mantissa=if(position==0)0.U(23.W) else Cat(frac(position-1,0),0.U((23-position).W))
      leading->Cat(sign,(base-(m-1-position)).U(8.W),mantissa)
    })
    val normalExp=if(e==5)Cat(Mux(exp(4),8.U(4.W),7.U(4.W)),exp(3,0))
      else (exp.pad(9)+base.U)(7,0)
    Mux(exp.andR,Cat(sign,255.U(8.W),frac,0.U((23-m).W)),
      Mux(exp===0.U,Mux(frac===0.U,Cat(sign,0.U(31.W)),subnormal),
        Cat(sign,normalExp(7,0),frac,0.U((23-m).W))))
  }
  def apply(x:UInt,fmt:UInt):UInt = {
    val f4=VecInit(Seq(0x00000000L,0x3f000000L,0x3f800000L,0x3fc00000L,
      0x40000000L,0x40400000L,0x40800000L,0x40c00000L).map(_.U(32.W)))
    MuxLookup(fmt,x(31,0))(Seq(
      5.U->(f4(x(2,0))|Cat(x(3),0.U(31.W))),
      6.U->ieee(x(7,0),5,2), 7.U->ieee(x(15,0),5,10),
      8.U->Cat(x(15,0),0.U(16.W))))
  }
}

/** Expand source encodings before the existing operand register. IEEE input
  * classification then starts from registered FP32 values, rather than
  * following the subnormal decoder and runtime format selection. */
object ExpandSources {
  def apply(in:Request,broadcastA:Boolean=false,control:Option[UInt]=None,packedA:Option[Seq[UInt]]=None):ExpandedSources = {
    require(packedA.isEmpty || (broadcastA && packedA.get.length==16))
    val out=Wire(new ExpandedSources)
    val formats=if(control.isDefined)None else Some(Module(new SourceFormatReplicas))
    formats.foreach(_.io.fmt:=in.fmt)
    def isFmt(lane:Int,f:Int):Bool=control.map(_(19*lane+f)).getOrElse(formats.get.io.value(11*lane+f))
    val lanes=(0 until 16).map {lane=>
      val supported=Formats.floatingCodes.filter(f=>lane<64/Formats.widths(f))
      def operand(value:UInt,broadcast:Boolean):UInt={
        val terms=supported.map {f=>
          val w=Formats.widths(f)
          val element=if(broadcast)value(w-1,0)else value((lane+1)*w-1,lane*w)
          (isFmt(lane,f)&&in.mask(lane))->ExpandFloat(element.pad(32),f.U)
        }
        // Mux1H's single-input case forwards its data unconditionally.
        // Lanes 8..15 support only FP4, so explicitly preserve isolation
        // when another format or a masked FP4 lane is selected.
        if(terms.size==1)Mux(terms.head._1,terms.head._2,0.U(32.W))else Mux1H(terms)
      }
      (operand(packedA.map(_(lane)).getOrElse(in.a),broadcastA),operand(in.b,false))
    }
    out.a:=Cat(lanes.reverse.map(_._1));out.b:=Cat(lanes.reverse.map(_._2));out
  }
}
object PrepareOperands {
  def apply(in:Request,broadcastA:Boolean=false,source:Option[ExpandedSources]=None,control:Option[UInt]=None):PreparedOperands = {
    val out=Wire(new PreparedOperands);val q=in
    out.request:=q
    val expanded=source.getOrElse(ExpandSources(q,broadcastA))
    val formats=if(control.isDefined)None else Some(Module(new SourceFormatReplicas))
    formats.foreach(_.io.fmt:=q.fmt)
    val operations=if(broadcastA||control.isDefined)None else Some(Module(new SourceOpReplicas))
    operations.foreach(_.io.op:=q.op)
    def isFmt(lane:Int,f:Int):Bool=control.map(_(19*lane+f)).getOrElse(formats.get.io.value(11*lane+f))
    def isOp(lane:Int,op:Int):Bool=if(broadcastA)false.B
      else control.map(_(19*lane+11+op)).getOrElse(operations.get.io.value(8*lane+op))
    def normalize(lane:Int,a:UInt,b:UInt,c:UInt,one:BigInt,sign:BigInt):(UInt,UInt,UInt) = {
      val mul=isOp(lane,0);val add=isOp(lane,2)
      val sub=isOp(lane,3);val addOrSub=add||sub
      (
        Mux(addOrSub,one.U(32.W),a),Mux(addOrSub,a,b),
        Mux(mul,sign.U(32.W),Mux(addOrSub,b^Mux(sub,sign.U(32.W),0.U(32.W)),c)))
    }
    val lanes=(0 until 16).map {lane=>
      val enabled=Formats.floatingCodes.filter(f=>lane<64/Formats.widths(f)).map(f=>isFmt(lane,f)).reduce(_||_) && q.mask(lane)
      val a=expanded.a(32*lane+31,32*lane);val b=expanded.b(32*lane+31,32*lane)
      val c=Mux(enabled,q.acc(32*lane+31,32*lane),0.U(32.W))
      val normal=normalize(lane,a,b,c,BigInt("3f800000",16),BigInt("80000000",16))
      // ExpandSources already isolates both source operands by format and
      // lane mask. A MAC-only PE needs no second independently decoded gate
      // after expansion; only the accumulator still needs isolation here.
      (if(broadcastA)a else Mux(enabled,normal._1,0.U(32.W)),
       if(broadcastA)b else Mux(enabled,normal._2,0.U(32.W)),Mux(enabled,normal._3,0.U(32.W)))
    }
    out.floating.a:=Cat(lanes.reverse.map(_._1))
    out.floating.b:=Cat(lanes.reverse.map(_._2))
    out.floating.c:=Cat(lanes.reverse.map(_._3))
    out
  }
}

object IntegerToFloat {
  def apply(x:UInt,w:Int,stages:Int,ce:Bool):(UInt,UInt) = {
    val sign=x(w-1);val neg=if(stages==2)(-x.asSInt).asUInt else FastCarry.negate(x,w)
    val mag=Mux(sign,neg,x)
    val s1=RegEnable(sign,ce);val m1=RegEnable(mag,ce)
    val leading=if(stages==2)PriorityEncoder(Reverse(mag)) else {
      val tree=Module(new LeadingZeroCounter(w));tree.io.in_i:=m1;tree.io.cnt_o
    }
    val idx=RegEnable((w-1).U-leading,ce)
    val m=if(stages==2)m1 else RegEnable(m1,ce)
    val s=if(stages==2)s1 else RegEnable(s1,ce)
    val right=if(stages==2)Mux(idx>23.U,idx-23.U,0.U)else
      RegEnable(Mux(leading<(w-24).U,(w-24).U-leading,0.U),ce)
    val left=if(stages==2)Mux(idx<23.U,23.U-idx,0.U)else
      RegEnable(Mux(leading>(w-24).U,leading-(w-24).U,0.U),ce)
    val guardIndex=if(stages==2)right-1.U else RegEnable((w-25).U-leading,ce)
    val keep=Mux(idx>23.U,(m>>right)(23,0),(m.pad(math.max(w,24))<<left)(23,0))
    val guard=right=/=0.U && (m>>guardIndex)(0)
    val sticky=if(stages==2) {
      val lowMask=((1.U((w+1).W)<<Mux(right===0.U,0.U,right-1.U))-1.U)(w-1,0)
      right>1.U && (m&lowMask).orR
    }else (0 until w).map(i=>m(i) && right>(i+1).U).reduce(_||_)
    val exp=idx+&127.U
    val zero= !m.orR
    val (k,g,t,e,z,sgn)=if(stages==2)(keep,guard,sticky,exp,zero,s) else
      (RegEnable(keep,ce),RegEnable(guard,ce),RegEnable(sticky,ce),RegEnable(exp,ce),RegEnable(zero,ce),RegEnable(s,ce))
    val increment=g&&(t||k(0))
    val rounded=if(stages==2)k+&increment else FastCarry.add(k.pad(25),0.U,25,increment)
    val exponent=e+rounded(24)
    val overflow=exponent>=255.U
    val data=Mux(z,0.U(32.W),Mux(overflow,Cat(sgn,255.U(8.W),0.U(23.W)),
      Cat(sgn,exponent(7,0),Mux(rounded(24),rounded(23,1),rounded(22,0)))))
    val flags=Mux(z,0.U(5.W),Cat(0.U(2.W),overflow,false.B,g||t||overflow))
    val result=RegEnable(data,ce);val status=RegEnable(flags,ce)
    if(stages==2)(result,status) else (Pipes.delay(result,stages-4,ce),Pipes.delay(status,stages-4,ce))
  }
}

/** The elastic arithmetic uses two captures. The four-stage mesh adds a packed result capture. */
class SimdAlu(cfg:Config,streaming:Boolean=false,predecodedFloat:Boolean=false,reservedOutput:Boolean=false) extends Module with RequireSyncReset {
  require(!reservedOutput,"F2 uses an elastic response")
  val fourStage=streaming && cfg.fourStageStreaming
  val io=IO(new Bundle {
    val in=Flipped(Decoupled(new Request));val out=Decoupled(new Response)
    val floating=if(predecodedFloat)Some(Input(new ExpandedFloating))else None
    val wordValid=if(reservedOutput)Some(Output(UInt(16.W)))else None
    val writeSelect=if(fourStage)Some(Output(UInt(16.W)))else None
  })
  val valid=RegInit(VecInit(Seq.fill(if(fourStage)3 else cfg.stages)(false.B)))
  io.in.ready:= (if(fourStage)true.B else !valid.last || io.out.ready)
  io.out.valid:=valid.last
  val ce=io.in.ready && (io.in.valid || valid.asUInt.orR)
  val firstEnable=if(fourStage)io.in.fire else ce
  val secondEnable=if(fourStage)valid(0) else ce
  when(if(fourStage)true.B else ce) {
    valid(0):=io.in.fire
    for(stage<-1 until valid.length) valid(stage):=valid(stage-1)
  }
  if(fourStage)when(io.out.valid){assert(io.out.ready,"four-stage streaming sink must accept each result")}
  if(streaming)when(io.in.fire){assert(io.in.bits.op===1.U,"array streaming arithmetic implements MAC")}

  val request=io.in.bits
  val q=if(fourStage)RegEnable(RegEnable(request,firstEnable),secondEnable) else Pipes.delay(request,cfg.stages,ce)
  val floating=if(predecodedFloat)io.floating.get else PrepareOperands(request,broadcastA=streaming).floating
  val (data,overflow,fpFlags)=SharedF2(request,q,floating,clock,firstEnable,secondEnable,io.in.fire,streaming,
    if(streaming)cfg.streamingPipeline else "baseline")
  val integer=Formats.isInteger(q.fmt)
  val unsupported= !Formats.computeValid(q.fmt)
  val illegal=unsupported || (!integer && q.op>3.U)
  val convert=q.op===7.U && integer

  val convertData=WireDefault(0.U(512.W))
  val convertFlags=WireDefault(0.U(5.W))
  if(!streaming) {
    for(f<-Formats.integerCodes) {
      val aw=Formats.accs(f)
      val conversions=(0 until 64/Formats.widths(f)).map {lane=>
        val (data,flags)=IntegerToFloat(request.acc((lane+1)*aw-1,lane*aw),aw,cfg.stages,ce)
        (Mux(q.mask(lane),data,0.U),Mux(q.mask(lane),flags,0.U))
      }
      when(q.fmt===f.U) {
        convertData:=Cat(conversions.reverse.map(_._1))
        convertFlags:=conversions.map(_._2).reduce(_|_)
      }
    }
  }

  val packed=Wire(new Response)
  packed.data:=Mux(illegal,0.U,Mux(convert,convertData,data))
  packed.flags:=Mux(illegal,0.U,Mux(integer,Mux(convert,convertFlags,0.U),fpFlags))
  packed.overflow:=Mux(integer && !convert,overflow,0.U)
  packed.illegal:=illegal
  packed.ctx:=q.ctx;packed.tag:=q.tag
  if(fourStage) {
    val e3Result=RegEnable(packed,valid(1))
    val e3WriteSelect=RegEnable(UIntToOH(q.ctx,16),valid(1))
    io.out.bits:=e3Result
    io.writeSelect.get:=e3WriteSelect
  }else io.out.bits:=packed
}
