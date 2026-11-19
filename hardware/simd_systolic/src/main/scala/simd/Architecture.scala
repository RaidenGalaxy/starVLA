package simd

import java.nio.file.{Files,Paths}
import java.util.Properties

/** The same checked-in contract is consumed by Python and physical scripts. */
object Architecture {
  private val properties=new Properties
  private val stream=Files.newInputStream(Paths.get("configs/architecture.properties"))
  try properties.load(stream) finally stream.close()
  Option(properties.getProperty("technology_config")).foreach {file=>
    val technology=new Properties
    val input=Files.newInputStream(Paths.get(file))
    try technology.load(input) finally input.close()
    val keys=technology.stringPropertyNames.iterator
    while(keys.hasNext) {
      val key=keys.next()
      require(!properties.containsKey(key),s"architecture and technology keys overlap: $key")
      properties.setProperty(key,technology.getProperty(key))
    }
  }
  def value(key:String):String=Option(properties.getProperty(key)).getOrElse(
    throw new IllegalArgumentException(s"missing architecture property $key"))
  def number(key:String):Int=value(key).toInt
  val stages=number("stages")
  val sramReadLatency=number("sram_read_latency")
  require(stages==2 && Set("asap7","tsmc7").contains(value("process")),"only F2 and a declared technology are supported")
  require(number("rows")==8 && number("cols")==8,"acceptance architecture must remain 8x8")
  require(Seq("core_period_ps","memory_period_ps","dram_period_ps").map(number)==Seq(1000,2000,1000),
    "acceptance clocks must remain core=1GHz, memory=500MHz, DRAM=1ns")
  require(sramReadLatency==1 && number("sram_macro_depth")==1024 && number("sram_macro_width")==64 &&
    number("sram_macro_count")==16 && number("sram_capacity_bytes")==131072,"fixed 128KiB SRAM organization required")
  def identity:String = {
    val bytes=Files.readAllBytes(Paths.get("configs/architecture.properties"))
    val selected=Option(properties.getProperty("technology_config"))
    val all=selected.map(file=>bytes++Array(0.toByte)++Files.readAllBytes(Paths.get(file))).getOrElse(bytes)
    java.security.MessageDigest.getInstance("SHA-256").digest(all).map(b=>f"${b & 0xff}%02x").mkString
  }
}
