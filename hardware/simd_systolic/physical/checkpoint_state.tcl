# Stable across read_db processes. Include PG and signal pins and cell state;
# routed wire objects are intentionally separate from logical/placed state.
proc simd_write_checkpoint_state {path} {
 set block [ord::get_db_block]
 set records {}
 foreach inst [$block getInsts] {
  lappend records [list INST [$inst getName] [[$inst getMaster] getName] [$inst getLocation] \
   [$inst getOrient] [$inst getPlacementStatus] [$inst isDoNotTouch]]
  foreach pin [$inst getITerms] {
   set net [$pin getNet];set name NULL
   if {$net ne "NULL"} {set name [$net getName]}
   lappend records [list PIN [$inst getName] [[$pin getMTerm] getName] $name [$pin isSpecial]]
  }
 }
 foreach net [$block getNets] {
  lappend records [list NET [$net getName] [$net getSigType] [$net isSpecial] [$net isDoNotTouch]]
 }
 foreach pin [$block getBTerms] {
  set net [$pin getNet];set name NULL
  if {$net ne "NULL"} {set name [$net getName]}
  lappend records [list PORT [$pin getName] [$pin getIoType] [$pin getSigType] $name]
 }
 set stream [open $path w]
 foreach record [lsort $records] {puts $stream $record}
 close $stream
}
