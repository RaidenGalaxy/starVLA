# Connect a single-supply core while preserving every signal and placed cell.
proc simd_core_signal_state {} {
 set records {}
 foreach inst [[ord::get_db_block] getInsts] {
  set pins {}
  foreach pin [$inst getITerms] {
   if {[[$pin getMTerm] getSigType] in {POWER GROUND}} {continue}
   set net [$pin getNet]
   lappend pins [list [[$pin getMTerm] getName] [expr {$net eq "NULL" ? "NULL" : [$net getName]}]]
  }
  lappend records [list [$inst getName] [[$inst getMaster] getName] [$inst getLocation] \
   [$inst getOrient] [$inst getPlacementStatus] [$inst isDoNotTouch] [lsort $pins]]
 }
 return [lsort $records]
}
proc simd_prepare_core_power {strategy protected_helper out} {
 set before [simd_core_signal_state]
 source $strategy
 source $protected_helper
 simd_connect_protected_supplies
 pdngen -failed_via_report $out/pdn_failed_vias.rpt
 if {$before ne [simd_core_signal_state]} {error "Core PG generation changed signal wiring, cells, placement or protection"}
 check_power_grid -net VDD -error_file $out/pdn_VDD.rpt
 check_power_grid -net VSS -error_file $out/pdn_VSS.rpt
 puts SIMD_CORE_GRID_CONNECTED_SIGNALS_PRESERVED
}
