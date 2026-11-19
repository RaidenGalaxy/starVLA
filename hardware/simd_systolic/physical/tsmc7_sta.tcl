# One authenticated PVT x RC scenario per PrimeTime process.
set_app_var search_path [concat $search_path $library_dirs]
set_app_var link_path [concat [list *] $timing_libraries]
set_app_var timing_save_pin_arrival_and_slack true
read_verilog $netlist
if {![link_design $top]} {error "PrimeTime link failed"}
set_units -time ns -capacitance pF
read_sdc $sdc
set_propagated_clock [all_clocks]
read_parasitics $spef
update_timing -full
redirect -file $out/reset_pulse_pins.rpt {
  foreach_in_collection pin [all_registers -async_pins] {puts "SIMD_RESET_PULSE_PIN [get_object_name $pin]"}
}
if {$dual_clock} {
  source $cdc_helper
  redirect -file $out/gray_skew.rpt {simd_audit_gray_skew}
}
redirect -file $out/annotation.rpt {report_annotated_parasitics -check}
redirect -file $out/check_timing.rpt {check_timing -verbose}
redirect -file $out/input_slew.rpt {
  foreach_in_collection port [all_inputs] {
    set fixed true
    foreach attr {input_transition_fall_max input_transition_fall_min input_transition_rise_max input_transition_rise_min} {
      set value [get_attribute -quiet $port $attr]
      if {![string is double -strict $value] || abs($value-0.050)>0.000001} {set fixed false}
    }
    if {$fixed} {puts "SIMD_FIXED_INPUT_SLEW [get_object_name $port]"}
  }
}
redirect -file $out/coverage.rpt {report_analysis_coverage -status_details {untested violated} -nosplit}
redirect -file $out/electrical.rpt {report_constraint -all_violators -max_transition -max_capacitance -max_fanout -min_pulse_width -min_period}
redirect -file $out/setup.rpt {report_timing -delay_type max -max_paths 100 -significant_digits 6}
redirect -file $out/hold.rpt {report_timing -delay_type min -max_paths 100 -significant_digits 6}
redirect -file $out/global_timing.rpt {report_global_timing -significant_digits 6}
redirect -file $out/clock.rpt {report_clock -skew}
redirect -file $out/exceptions.rpt {report_exceptions}
foreach delay {max min} {
  set paths [get_timing_paths -delay_type $delay -max_paths 1]
  if {[sizeof_collection $paths] != 1} {error "No constrained timing paths"}
  set worst [get_attribute $paths slack]
  # A zero violation count establishes TNS=0 without summing duplicate
  # rise/fall or path-group representations of the same endpoint.
  set violations [get_timing_paths -delay_type $delay -slack_lesser_than 0 -max_paths 1]
  puts "SIMD_TIMING $delay $worst [sizeof_collection $violations]"
}
write_sdf $out/design.sdf
