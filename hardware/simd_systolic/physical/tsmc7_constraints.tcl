# Synopsys collections and actual register connectivity. Units: ns / pF.
proc simd_constrain {dual_clock {mapped 0}} {
  set_units -time ns -capacitance pF
  if {$dual_clock} {
    create_clock -name core -period 1.000 [get_ports io_coreClock]
    create_clock -name memory -period 2.000 [get_ports io_memoryClock]
    set inputs [remove_from_collection [all_inputs] [get_ports {io_coreClock io_memoryClock io_coreReset}]]
    set_input_delay 0.100 -clock memory $inputs
    set_input_delay 0.100 -clock core [get_ports io_coreReset]
    set_input_transition 0.050 [get_ports io_coreReset]
    set_input_transition 0.050 [get_ports {io_coreClock io_memoryClock}]
    set outputs [remove_from_collection [all_outputs] [get_ports io_coreActive]]
    set_output_delay 0.100 -clock memory $outputs
    set_output_delay 0.100 -clock core [get_ports io_coreActive]
    if {$mapped} {simd_gray_constraints}
  } else {
    create_clock -name core -period 1.000 [get_ports clock]
    set_input_transition 0.050 [get_ports clock]
    set inputs [remove_from_collection [all_inputs] [get_ports clock]]
    set_input_delay 0.100 -clock core $inputs
    set_output_delay 0.100 -clock core [all_outputs]
  }
  set_clock_uncertainty 0.050 [all_clocks]
  set_input_transition 0.050 $inputs
  set_load 0.003898 [all_outputs]
}

proc simd_intersect {left right} {
  return [remove_from_collection $left [remove_from_collection $left $right]]
}

proc simd_gray_buses {} {
  # Logical stage names survive both hierarchical and flat netlist export.
  # Cell types, clock pins and data pins come from the loaded libraries.
  set prefixes [dict create]
  foreach_in_collection cell [get_cells -hierarchical -filter {full_name =~ *wg1_reg* || full_name =~ *rg1_reg*}] {
    if {[regexp {^(.*)/(wg|rg)1_reg} [get_object_name $cell] -> prefix direction]} {dict set prefixes $prefix 1}
  }
  if {[dict size $prefixes] != 8} {error "Expected eight retained CDC FIFO stage groups"}
  set buses {}
  set data_pins [all_registers -data_pins]
  foreach path [lsort [dict keys $prefixes]] {
    foreach direction {wg rg} {
      set first [get_cells -hierarchical -filter "full_name =~ ${path}/${direction}1_reg*"]
      set second [get_cells -hierarchical -filter "full_name =~ ${path}/${direction}2_reg*"]
      set width [sizeof_collection $first]
      if {$width < 3 || $width != [sizeof_collection $second]} {error "CDC stage missing: $path/$direction"}
      set first_d [simd_intersect [get_pins -of_objects $first] $data_pins]
      set second_d [simd_intersect [get_pins -of_objects $second] $data_pins]
      if {[sizeof_collection $first_d] != $width || [sizeof_collection $second_d] != $width} {error "CDC data pins ambiguous: $path/$direction"}
      set launch [all_fanin -flat -startpoints_only -only_cells -to $first_d]
      if {[sizeof_collection $launch] != $width} {error "CDC Gray launch bits missing: $path/$direction"}
      set previous [all_fanin -flat -startpoints_only -only_cells -to $second_d]
      set consumers [all_fanout -flat -endpoints_only -from [get_pins -of_objects $first -filter {direction == out}]]
      if {[sizeof_collection [simd_intersect $previous $first]] != $width || [sizeof_collection $previous] != $width ||
          [sizeof_collection $consumers] != $width || [sizeof_collection [simd_intersect $consumers $second_d]] != $width} {
        error "CDC first stage bypass or missing second-stage connection: $path/$direction"
      }
      # DC has no get_clocks -of_objects or PT-style is_data_pin attribute.
      # Use shared register queries to identify the actual launching domain.
      set clocks [get_clocks -quiet SIMD_NO_SUCH_CLOCK]
      foreach_in_collection clock [all_clocks] {
        set launched [simd_intersect $launch [all_registers -clock [get_object_name $clock]]]
        if {[sizeof_collection $launched] == $width} {set clocks [add_to_collection $clocks $clock]}
      }
      if {[sizeof_collection $clocks] != 1} {error "CDC launch clock ambiguous: $path/$direction"}
      set budget [expr {0.8 * [get_attribute $clocks period]}]
      lappend buses [list $path $direction $width $budget $launch $first_d $second_d $first $second]
    }
  }
  if {[llength $buses] != 16} {error "Incomplete Gray bus inventory"}
  return $buses
}

proc simd_gray_constraints {{native_async 0}} {
  foreach bus [simd_gray_buses] {
    lassign $bus path direction width budget launch first_d second_d first second
    set_max_delay -ignore_clock_latency $budget -from $launch -to $first_d
    set_false_path -hold -from $launch -to $first_d
    set_dont_touch $first
    set_dont_touch $second
    puts "SIMD_GRAY_BUS $path $direction $width $budget"
  }
  foreach pins [simd_reset_stages $native_async] {
    lassign $pins path stages async_pins
    # Only the external asynchronous assertion pins are exempt. The second
    # stage's Q -> functional reset release and first -> second remain timed.
    set_false_path -from [get_ports {io_coreReset io_memoryReset}] -to $async_pins
    set_dont_touch $stages
    puts "SIMD_RESET_SYNC $path"
  }
  lassign [simd_toggle_stage] path first second launch first_d budget
  set_max_delay -ignore_clock_latency $budget -from $launch -to $first_d
  set_false_path -hold -from $launch -to $first_d
  set_dont_touch $first
  set_dont_touch $second
  puts "SIMD_TOGGLE_SYNC $path $budget"
}

proc simd_toggle_stage {} {
  set syncs [get_cells -hierarchical -filter {ref_name =~ SimdToggleSynchronizer*}]
  if {[sizeof_collection $syncs] != 1} {error "Expected one retained tile toggle synchronizer"}
  set path [get_object_name $syncs]
  set first [get_cells -hierarchical -filter "full_name =~ ${path}/first_reg*"]
  set second [get_cells -hierarchical -filter "full_name =~ ${path}/second_reg*"]
  if {[sizeof_collection $first] != 1 || [sizeof_collection $second] != 1} {error "Toggle synchronizer must retain two flops"}
  set data_pins [all_registers -data_pins]
  set first_d [simd_intersect [get_pins -of_objects $first] $data_pins]
  set second_d [simd_intersect [get_pins -of_objects $second] $data_pins]
  set launch [all_fanin -flat -startpoints_only -only_cells -to $first_d]
  set previous [all_fanin -flat -startpoints_only -only_cells -to $second_d]
  set consumers [all_fanout -flat -endpoints_only -from [get_pins -of_objects $first -filter {direction == out}]]
  if {[sizeof_collection $launch] != 1 || [sizeof_collection $previous] != 1 ||
      [sizeof_collection [simd_intersect $previous $first]] != 1 || [sizeof_collection $consumers] != 1 ||
      [sizeof_collection [simd_intersect $consumers $second_d]] != 1} {error "Toggle synchronizer bypass or ambiguous wiring"}
  set clocks [get_clocks -quiet SIMD_NO_SUCH_CLOCK]
  foreach_in_collection clock [all_clocks] {
    if {[sizeof_collection [simd_intersect $launch [all_registers -clock [get_object_name $clock]]]] == 1} {
      set clocks [add_to_collection $clocks $clock]
    }
  }
  if {[sizeof_collection $clocks] != 1} {error "Toggle source clock ambiguous"}
  return [list $path $first $second $launch $first_d [expr {0.8*[get_attribute $clocks period]}]]
}

proc simd_reset_stages {{native_async 0}} {
  set result {}
  set syncs [get_cells -hierarchical -filter {ref_name =~ SimdResetSynchronizer*}]
  if {[sizeof_collection $syncs] < 2} {error "Reset release synchronizers missing"}
  if {$native_async} {
    set register_async [all_registers -async_pins]
  } else {
    # Design Compiler has no -async_pins option.
    set data_and_clock [add_to_collection [all_registers -data_pins] [all_registers -clock_pins]]
  }
  foreach_in_collection sync $syncs {
    set path [get_object_name $sync]
    set stages [get_cells -hierarchical -filter "full_name =~ ${path}/first_reg* || full_name =~ ${path}/second_reg*"]
    if {[sizeof_collection $stages] != 2} {error "Reset release requires two flops: $path"}
    set inputs [get_pins -of_objects $stages -filter {direction == in}]
    if {$native_async} {
      set async_pins [simd_intersect $inputs $register_async]
    } else {
      set async_pins [remove_from_collection $inputs $data_and_clock]
    }
    if {[sizeof_collection $async_pins] != 2} {
      error "Expected two asynchronous assertion pins for $path, got [get_object_name $async_pins]"
    }
    lappend result [list $path $stages $async_pins]
  }
  return $result
}

proc simd_audit_gray_skew {} {
  set bad 0
  foreach bus [simd_gray_buses] {
    lassign $bus path direction width budget launch first_d second_d first second
    set earliest 1e30
    set latest -1e30
    foreach_in_collection pin $first_d {
      puts "SIMD_ASYNC_HOLD_PIN [get_object_name $pin]"
      set lo [get_attribute $pin min_arrival]
      set hi [get_attribute $pin max_arrival]
      if {![string is double -strict $lo] || ![string is double -strict $hi] || $lo > $hi || abs($lo)>1e6 || abs($hi)>1e6} {
        error "Missing propagated arrival window: [get_object_name $pin]"
      }
      set earliest [expr {min($earliest,$lo)}]
      set latest [expr {max($latest,$hi)}]
    }
    set span [expr {$latest-$earliest}]
    if {$span > $budget} {incr bad}
    puts "SIMD_GRAY_SKEW $path $direction $width $span $budget"
  }
  foreach item [simd_reset_stages 1] {
    lassign $item path stages async_pins
    foreach_in_collection pin $async_pins {puts "SIMD_RESET_ASSERTION_PIN [get_object_name $pin]"}
  }
  lassign [simd_toggle_stage] path first second launch first_d budget
  puts "SIMD_ASYNC_HOLD_PIN [get_object_name $first_d]"
  puts "SIMD_TOGGLE_SYNC $path $budget"
  # PT cannot statically infer pulse width on an asynchronous data pin.
  # Keep those library checks in coverage and require the SDF reset replay.
  foreach_in_collection pin [all_registers -async_pins] {
    puts "SIMD_RESET_PULSE_PIN [get_object_name $pin]"
  }
  puts "SIMD_GRAY_SKEW_VIOLATIONS $bad"
  return $bad
}
