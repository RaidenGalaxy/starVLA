# Design Compiler attributes are queried after mapping; a successful link is
# insufficient evidence that every leaf has a real implementation.
proc simd_mapped_audit {native_macro} {
  set unmapped [get_cells -hierarchical -filter {is_hierarchical == false && is_unmapped == true}]
  foreach_in_collection cell $unmapped {puts "SIMD_UNMAPPED [get_object_name $cell]"}
  if {[sizeof_collection $unmapped]} {error "Unmapped leaf cells remain"}
  set unknown [get_cells -hierarchical -filter "is_black_box == true && ref_name != $native_macro"]
  foreach_in_collection cell $unknown {puts "SIMD_UNKNOWN_REFERENCE [get_object_name $cell]"}
  if {[sizeof_collection $unknown]} {error "Unexpected black boxes remain"}
  if {[sizeof_collection [all_registers -level_sensitive]]} {error "Unexpected latches remain"}
  puts "SIMD_MAPPED_AUDIT 0 0 0"
}
