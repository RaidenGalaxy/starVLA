package simd

import chisel3._
import chisel3.util._
import _root_.circt.stage.ChiselStage

class ArbitrationProbe(legacy:Boolean) extends Module {
  val io=IO(new ArbiterIO(UInt(8.W),2))
  if(legacy){val arb=Module(new RRArbiter(UInt(8.W),2));io<>arb.io}
  else {val arb=Module(new ResetRoundRobin2(UInt(8.W)));io<>arb.io}
}

object GenerateArbitrationProbe extends App {
  ChiselStage.emitSystemVerilogFile(new ArbitrationProbe(args.lift(1).contains("legacy")),
    Array("--target-dir",args(0)),Array("--disable-all-randomization","-strip-debug-info"))
}
