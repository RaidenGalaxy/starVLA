package simd

import chisel3._
import chisel3.util._

/** The two-input RR policy, with a defined priority at each reset epoch.
  * lastGrant=0 matches the former two-state startup behavior: input 1 wins
  * the first simultaneous request. Update priority only after acceptance.
  */
class ResetRoundRobin2[T <: Data](gen:T) extends Module {
  val io=IO(new ArbiterIO(gen,2))
  val lastGrant=RegInit(false.B)
  val second=io.in(1).valid && !lastGrant
  val chosen=second || !io.in(0).valid
  io.chosen:=chosen
  io.out.valid:=Mux(chosen,io.in(1).valid,io.in(0).valid)
  io.out.bits:=Mux(chosen,io.in(1).bits,io.in(0).bits)
  io.in(0).ready:= !second && io.out.ready
  io.in(1).ready:=(!lastGrant || !(second || io.in(0).valid)) && io.out.ready
  when(io.out.fire){lastGrant:=chosen}
}
