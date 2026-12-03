package simd

import chisel3._
import chisel3.util._

class SharedProduct(bits:Int,width:Int) extends BlackBox(Map("BITS"->bits,"WIDTH"->width)) {
  override def desiredName="SimdSharedProduct"
  val io=IO(new Bundle {
    val a=Input(UInt(bits.W));val b=Input(UInt(bits.W))
    val term0=Output(UInt(width.W));val term1=Output(UInt(width.W))
  })
}
class SharedAccumulate(width:Int,rowCount:Int,predecodeLead:Boolean,csaCut:Boolean)
    extends BlackBox(Map("WIDTH"->width,"ROWS"->rowCount,"PREDECODE_LEAD"->(if(predecodeLead)1 else 0),
      "CSA_CUT"->(if(csaCut)1 else 0))) {
  override def desiredName="SimdSharedAccumulate"
  val io=IO(new Bundle {
    val clock=Input(Clock());val ce=Input(Bool())
    val rows=Input(UInt((rowCount*width).W));val cin=Input(Bool());val fp_subtract=Input(Bool())
    val sum=Output(UInt(width.W));val reverse_magnitude=Output(Bool())
    val leading_zero_count=Output(UInt(6.W));val lzc_zeroes=Output(Bool())
  })
}
class SharedFp32(narrowExponents:Boolean,fourStage:Boolean,earlyNorm:Boolean)
    extends BlackBox(Map("NARROW_EXPONENTS"->(if(narrowExponents)1 else 0),
      "CAPTURE_MAGNITUDE"->(if(fourStage)1 else 0),"EARLY_NORM"->(if(earlyNorm)1 else 0))) {
  override def desiredName="SimdSharedFp32"
  val io=IO(new Bundle {
    val clock=Input(Clock());val ce=Input(Bool());val ce2=Input(Bool())
    val a=Input(UInt(32.W));val b=Input(UInt(32.W));val c=Input(UInt(32.W))
    val mantissa_a=Output(UInt(24.W));val mantissa_b=Output(UInt(24.W))
    val addend_shifted=Output(UInt(76.W));val inject_carry_in=Output(Bool());val effective_subtraction=Output(Bool())
    val sum_q=Input(UInt(76.W));val reverse_magnitude=Input(Bool())
    val leading_zero_count=Input(UInt(6.W));val lzc_zeroes=Input(Bool())
    val result=Output(UInt(32.W));val flags=Output(UInt(5.W))
  })
}

object SharedF2 {
  private val productWidths=Seq(32,32,16,16,8,8,8,8,4,4,4,4,4,4,4,4)
  private val sumWidths=Seq.fill(2)(81) ++ Seq.fill(14)(77)

  def apply(request:Request,q:Request,floating:ExpandedFloating,clock:Clock,ce:Bool,ce2:Bool,
      fire:Bool,streaming:Boolean,pipeline:String): (UInt,UInt,UInt) = {
    def pick(choices:Seq[(Bool,UInt)]):UInt =
      choices.map {case (selected,value)=>Mux(selected,value,0.U)}.reduce(_|_)
    def product(w:Int,r:Int,a:UInt,b:UInt):Seq[UInt] = {
      val unit=Module(new SharedProduct(w+1,r))
      unit.io.a:=a;unit.io.b:=b
      Seq(unit.io.term0,unit.io.term1)
    }
    def signedWord(x:UInt,w:Int):UInt=x.asSInt.pad(w).asUInt
    def shifted(x:UInt,amount:Int,width:Int):UInt=(x<<amount).pad(width)(width-1,0)
    def word(x:UInt,lane:Int,w:Int):UInt=x((lane+1)*w-1,lane*w)

    val op=if(streaming)1.U else request.op
    val multiply=op<=1.U
    val addOrSub=op===2.U || op===3.U
    val cores=productWidths.zip(sumWidths).zipWithIndex.map { case ((w,r),lane)=>
      val integerFormats=Formats.integerCodes.filter(f=>lane<64/Formats.widths(f))
      val fpFormats=Formats.floatingCodes.filter(f=>lane<64/Formats.widths(f))
      def active(f:Int):Bool=request.fmt===f.U && request.mask(lane)
      val fpActive=fpFormats.map(active).reduce(_||_)

      def intOperand(x:UInt,broadcast:Boolean):UInt=pick(integerFormats.map {f=>
        val width=Formats.widths(f)
        active(f)->signedWord(word(x,if(broadcast)0 else lane,width),w)
      })
      val a=intOperand(request.a,streaming)
      val b=intOperand(request.b,false)
      val acc=pick(integerFormats.map {f=>active(f)->signedWord(word(request.acc,lane,Formats.accs(f)),r)})

      val fp=Module(new SharedFp32(narrowExponents=lane>=4,fourStage=pipeline!="baseline",earlyNorm=pipeline=="four_stage_norm"))
      fp.io.clock:=clock;fp.io.ce:=ce;fp.io.ce2:=ce2
      fp.io.a:=word(floating.a,lane,32);fp.io.b:=word(floating.b,lane,32);fp.io.c:=word(floating.c,lane,32)
      when(fire && !fpActive) {
        assert(fp.io.a===0.U && fp.io.b===0.U && fp.io.c===0.U,"inactive FP lane saw live operands")
      }
      val capacity=math.min(w,24)
      // Exact expansion leaves zeros below each format's native precision.
      // Keep the high bits that fit this lane and restore their weight after
      // compression using a constant shift.
      def multiplicand(intValue:UInt,mantissa:UInt):UInt =
        Mux(fpActive,mantissa(23,24-capacity).pad(w+1),Mux(multiply,signedWord(intValue,w+1),0.U))
      val terms=product(w,r,multiplicand(a,fp.io.mantissa_a),multiplicand(b,fp.io.mantissa_b))
      (fp,fpActive,a,b,acc,terms,capacity)
    }

    val lanes=cores.zipWithIndex.map {case ((fp,fpActive,a,b,acc,terms,capacity),lane)=>
      val r=sumWidths(lane)
      val productRows=terms.map(term=>Mux(fpActive,shifted(term,2*(24-capacity)+2,r),term))
      val integerAddSub=addOrSub && !fpActive
      val first=Mux(integerAddSub,signedWord(a,r),productRows.head)
      val second=Mux(integerAddSub,0.U,productRows(1))
      val addSubOperand=signedWord(b,r)
      val integerAddend=Mux(addOrSub,Mux(op===3.U,~addSubOperand,addSubOperand),Mux(op===1.U,acc,0.U))
      val fpAddend=signedWord(Cat(fp.io.effective_subtraction,fp.io.addend_shifted),r)
      val rows=Seq(first,second,Mux(fpActive,fpAddend,integerAddend))
      val sum=Module(new SharedAccumulate(r,rows.size,predecodeLead=lane<4,csaCut=pipeline=="four_stage_csa"))
      sum.io.clock:=clock;sum.io.ce:=ce;sum.io.rows:=Cat(rows.reverse)
      sum.io.cin:=Mux(fpActive,fp.io.inject_carry_in,op===3.U)
      sum.io.fp_subtract:=fpActive && fp.io.effective_subtraction
      fp.io.sum_q:=sum.io.sum(75,0);fp.io.reverse_magnitude:=sum.io.reverse_magnitude
      fp.io.leading_zero_count:=sum.io.leading_zero_count;fp.io.lzc_zeroes:=sum.io.lzc_zeroes

      val integerResult=if(streaming) RegEnable(sum.io.sum,ce2) else {
        val logic=MuxLookup(op,0.U)(Seq(4.U->(a&b),5.U->(a|b),6.U->(a^b)))
        val masked=pick(Formats.integerCodes.filter(f=>lane<64/Formats.widths(f)).map {f=>
          (request.fmt===f.U)->logic(Formats.widths(f)-1,0).pad(r)
        })
        val isLogic=RegEnable(op>=4.U && op<=6.U,ce)
        val logicResult=RegEnable(masked,ce)
        RegEnable(Mux(isLogic,logicResult,sum.io.sum),ce)
      }
      (integerResult,fp.io.result,fp.io.flags)
    }

    val intData=pick(Formats.integerCodes.map {f=>
      val aw=Formats.accs(f)
      val pieces=lanes.take(64/Formats.widths(f)).zipWithIndex.map {case ((result,_,_),lane)=>
        Mux(q.mask(lane),result(aw-1,0),word(q.acc,lane,aw))
      }
      (q.fmt===f.U)->Cat(pieces.reverse).pad(512)
    })
    val intOverflow=pick(Formats.integerCodes.map {f=>
      val aw=Formats.accs(f)
      val pieces=lanes.take(64/Formats.widths(f)).zipWithIndex.map {case ((result,_,_),lane)=>
        q.mask(lane) && (result(aw)^result(aw-1))
      }
      val overflow=Wire(UInt(16.W));overflow:=Cat(pieces.reverse)
      (q.fmt===f.U)->overflow
    })
    val fpData=pick(Formats.floatingCodes.map {f=>
      val pieces=lanes.take(64/Formats.widths(f)).zipWithIndex.map {case ((_,result,_),lane)=>
        Mux(q.mask(lane),result,word(q.acc,lane,32))
      }
      (q.fmt===f.U)->Cat(pieces.reverse).pad(512)
    })
    val fpFlags=lanes.zipWithIndex.map {case ((_,_,flags),lane)=>
      Mux(q.mask(lane) && Formats.mask(q.fmt)(lane),flags,0.U)
    }.reduce(_|_)
    (Mux(Formats.isInteger(q.fmt),intData,fpData),intOverflow,fpFlags)
  }
}
