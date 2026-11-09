# Select actual heavily loaded, small combinational drivers. Clocks and ties
# never enter the guarded signal-repair engine. Selection does not mutate DB.
proc simd_select_weak_drivers {minimum limit report} {
 set block [ord::get_db_block]
 set candidates {}
 foreach inst [$block getInsts] {
  set master [[$inst getMaster] getName]
  if {![regexp {^(INVx1|AND[2-5]x1|OR[2-5]x1|NAND[2-5]x1|NOR[2-5]x1|AOI[0-9]+x1|OAI[0-9]+x1|XOR2x1|XNOR2x1)_ASAP7_75t_R$} $master]} {continue}
  foreach pin [$inst getITerms] {
   if {[[$pin getMTerm] getIoType] ne "OUTPUT"} {continue}
   set net [$pin getNet]
   if {$net eq "NULL" || [$net getSigType] in {POWER GROUND CLOCK}} {continue}
   set sinks 0;set clock_net false;set drivers 0
   foreach endpoint [$net getITerms] {
    set term [$endpoint getMTerm]
    if {[$term getIoType] eq "OUTPUT"} {incr drivers}
    if {[$term getIoType] ne "INPUT" || [$term getSigType] in {POWER GROUND}} {continue}
    if {[$term getSigType] eq "CLOCK" || [$term getName] in {CLK clk CK clock}} {set clock_net true}
    incr sinks
   }
   if {$clock_net || $drivers!=1 || $sinks<$minimum} {continue}
   lappend candidates [list $sinks [$net getName] [$inst getName] $master]
  }
 }
 set chosen [lrange [lsort -integer -decreasing -index 0 $candidates] 0 [expr {$limit-1}]]
 set stream [open $report w]
 puts $stream "net\tinput_sinks\tdriver\tmaster"
 foreach record $chosen {
  lassign $record count net driver master
  puts $stream "$net\t$count\t$driver\t$master"
 }
 close $stream
 puts "SIMD_WEAK_DRIVER_CANDIDATES [llength $candidates] SELECTED [llength $chosen]"
 return $chosen
}
