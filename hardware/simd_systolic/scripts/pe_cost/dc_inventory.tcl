# Read back the authenticated DC checkpoint and export primitive instances.
set_app_var link_library [list * $tt25]
read_db $tt25
read_ddc $checkpoint
current_design SimdPE
if {![link]} {error "Cannot link SimdPE checkpoint"}
set stream [open $inventory w]
puts $stream "instance\tmaster\tarea_um2"
foreach_in_collection cell [get_cells -hierarchical -filter "is_hierarchical == false"] {
  puts $stream "[get_object_name $cell]\t[get_attribute $cell ref_name]\t[get_attribute $cell area]"
}
close $stream
