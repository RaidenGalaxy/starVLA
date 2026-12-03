# Configuration variables and authenticated reference libraries are supplied
# by synopsys.py. This file contains no licensed library data.
if {$append_svf} {set_svf -append $out/physical.svf} else {set_svf $out/physical.svf}
if {$resume_from eq ""} {
  create_lib -technology $tech_file -ref_libs $reference_libraries $design_library
  read_verilog -top $top $netlist
  current_block $top
  link_block
} else {
  open_lib $design_library
  open_block $top/$resume_from
}
# Application options and reference-cell rules are session state. Reapply
# the authenticated recipe after reopening a saved block as well.
redirect -file $out/node7_policy.rpt {set_technology -node 7 -report_only}
set_technology -node 7
foreach {layer direction} $routing_directions {
  set object [get_layers $layer]
  if {[sizeof_collection $object] != 1} {error "Missing native routing layer: $layer"}
  if {[get_attribute $object routing_direction] ne $direction} {
    set_attribute $object routing_direction $direction
  }
  if {[get_attribute $object routing_direction] ne $direction} {
    error "Could not set native routing direction: $layer"
  }
}
derive_design_level_via_regions
set_host_options -max_cores $jobs
set_ignored_layers -min_routing_layer $min_layer -max_routing_layer $max_layer
set_units -time ns -capacitance pF
source $placement_rules
source $antenna_rules
set_stdcell_filler_rules -regular_lib_cells [get_lib_cells $fillers]
set_lib_cell_purpose -exclude cts [get_lib_cells */*]
set_lib_cell_purpose -include cts [get_lib_cells $clock_cells]
set_lib_cell_purpose -include optimization [get_lib_cells [list $tie_high $tie_low]]
set_auto_disable_drc_nets -constant false
proc simd_checkpoint {stage} {
  global top out
  save_block -as $top/$stage
  save_lib
  set_svf -off
  file mkdir $out/checkpoints
  set guidance $out/checkpoints/${stage}.svf
  file copy -force $out/physical.svf $guidance
  set_svf -append $out/physical.svf
  puts "SIMD_CHECKPOINT_SVF $stage [lindex [exec sha256sum $guidance] 0]"
  puts "SIMD_CHECKPOINT $stage"
  flush stdout
  if {$stage ni {initial_place initial_drc initial_opto final_place final_opto} &&
      ![string match route_eco_* $stage]} {
    redirect -file $out/${stage}_qor.rpt {report_qor}
    redirect -file $out/${stage}_setup.rpt {report_timing -delay_type max -max_paths 30 -significant_digits 6}
    redirect -file $out/${stage}_hold.rpt {report_timing -delay_type min -max_paths 30 -significant_digits 6}
  }
}
proc simd_count_drc_errors {label} {
  global out
  set total 0
  set index 0
  foreach_in_collection data [get_drc_error_data -all -quiet] {
    if {[get_attribute $data open_mode] eq "closed"} {
      set data [open_drc_error_data $data]
    }
    set count [sizeof_collection [get_drc_errors -error_data $data -quiet]]
    incr total $count
    puts "SIMD_DRC_DATA $label $index $count"
    # Checker data may be attached, closed and not yet saved. Preserve its
    # complete contents before closing; save_drc_error_data is external-only.
    write_drc_error_data -error_data $data -file_name $out/${label}_${index}.err -overwrite
    close_drc_error_data -force $data
    incr index
  }
  return $total
}
proc simd_clear_drc_data {} {
  set data [get_drc_error_data -all -quiet]
  if {[sizeof_collection $data]} {remove_drc_error_data -force $data}
}
proc simd_audit_pg {stage} {
  global out expected_macros sram_native macro_pg_marker_count macro_pg_marker_sha256
  global python_executable pg_audit_script
  redirect -file $out/${stage}_summary.rpt {check_pg_drc -no_gui -output $out/${stage}_details.rpt}
  set stream [open $out/${stage}_summary.rpt r]
  set summary [read $stream]
  close $stream
  if {![regexp -line {^Total number of errors found: ([0-9]+)$} $summary match raw]} {
    # ICC2 omits the numeric summary when the checker finds zero errors.
    if {![regexp -line {^No errors found\.$} $summary]} {
      error "Missing PG DRC error count"
    }
    set raw 0
  }
  if {$expected_macros == 0} {return $raw}
  set macros [get_cells -hierarchical -filter "is_hard_macro == true && ref_name == $sram_native"]
  if {[sizeof_collection $macros] != $expected_macros} {error "Native macro inventory changed"}
  set inventory $out/${stage}_macro_boxes.tsv
  set stream [open $inventory w]
  foreach_in_collection macro $macros {
    set box [get_attribute $macro boundary_bbox]
    puts $stream [join [list [get_attribute $macro full_name] {*}[lindex $box 0] {*}[lindex $box 1]] "\t"]
  }
  close $stream
  set unexplained [exec $python_executable $pg_audit_script $out/${stage}_details.rpt $inventory \
    $raw $macro_pg_marker_count $macro_pg_marker_sha256 $out/${stage}_audit.json]
  puts "SIMD_PG_DRC $stage $raw $unexplained"
  return $unexplained
}
proc simd_connect_supply_pins {} {
  foreach {net aliases} {VDD {VDD VPP} VSS {VSS VBB}} {
    foreach alias $aliases {
      set pins [get_pins -physical_context -quiet */$alias]
      if {[sizeof_collection $pins]} {connect_pg_net -net $net $pins}
    }
  }
}
proc simd_supply_terminal {net layer} {
  set strap [index_collection [get_shapes -of_objects [get_nets $net] -filter "layer_name == $layer"] 0]
  if {[sizeof_collection $strap] != 1} {error "No $layer strap for supply $net"}
  set box [get_attribute $strap bbox]
  lassign [lindex $box 0] x0 y0
  lassign [lindex $box 1] x1 y1
  set access [list [list $x0 $y0] [list $x1 [expr {min($y1,$y0+$x1-$x0)}]]]
  create_terminal -port [get_ports $net] -boundary $access -layer $layer -name ${net}_$layer
}
proc simd_sram_placement_box {} {
  global expected_macros sram_native macro_channel
  set macros [get_flat_cells -filter "is_hard_macro == true && ref_name == $sram_native"]
  if {[sizeof_collection $macros] != $expected_macros} {error "Native SRAM inventory changed"}
  set core [get_attribute [current_block] core_area_bbox]
  lassign [lindex $core 0] core_x0 core_y0
  lassign [lindex $core 1] core_x1 core_y1
  set x0 $core_x1; set y0 $core_y1
  set x1 $core_x0; set y1 $core_y0
  foreach_in_collection macro $macros {
    set box [get_attribute $macro boundary_bbox]
    lassign [lindex $box 0] left bottom
    lassign [lindex $box 1] right top_edge
    set x0 [expr {min($x0,$left)}]
    set y0 [expr {min($y0,$bottom)}]
    set x1 [expr {max($x1,$right)}]
    set y1 [expr {max($y1,$top_edge)}]
  }
  set site [get_site_defs unit]
  set width [get_attribute $site width]
  set height [get_attribute $site height]
  # Round the SRAM envelope and its existing halos outwards onto site rows.
  set left [expr {max($core_x0,$core_x0+floor(($x0-$macro_channel-$core_x0)/$width)*$width)}]
  set bottom [expr {max($core_y0,$core_y0+floor(($y0-$macro_channel-$core_y0)/$height)*$height)}]
  set right [expr {min($core_x1,$core_x0+ceil(($x1+$macro_channel-$core_x0)/$width)*$width)}]
  set top_edge [expr {min($core_y1,$core_y0+ceil(($y1+$macro_channel-$core_y0)/$height)*$height)}]
  return [list [list $left $bottom] [list $right $top_edge]]
}
proc simd_sram_region_cells {box} {
  # Use the placement boundary of each leaf. Pin and layer geometry can
  # extend beyond a legal cell that abuts the exclusion boundary.
  lassign [lindex $box 0] x0 y0
  lassign [lindex $box 1] x1 y1
  return [get_flat_cells -quiet -filter \
    "is_hard_macro == false && is_placed == true && \
     boundary_bounding_box.ll_x < $x1 && boundary_bounding_box.ur_x > $x0 && \
     boundary_bounding_box.ll_y < $y1 && boundary_bounding_box.ur_y > $y0"]
}
proc simd_reserve_sram_region {} {
  global expected_macros sram_native
  if {!$expected_macros} {return}
  set name SIMD_SRAM_PLACEMENT_EXCLUSION
  set channels [get_placement_blockages -quiet ${name}_*]
  if {[sizeof_collection $channels]} {return}
  set legacy [get_placement_blockages -quiet $name]
  if {[sizeof_collection $legacy]} {remove_placement_blockages $legacy}
  set box [simd_sram_placement_box]
  set macros [get_flat_cells -filter "is_hard_macro == true && ref_name == $sram_native"]
  set macro_shapes {}
  foreach_in_collection macro $macros {
    append_to_collection macro_shapes [create_poly_rect -boundary [get_attribute $macro boundary_bbox]]
  }
  set region [create_poly_rect -boundary $box]
  set gaps [compute_polygons -objects1 $region -operation NOT -objects2 $macro_shapes]
  set index 0
  foreach_in_collection rectangle [split_polygons $gaps -output poly_rect] {
    create_placement_blockage -type hard -name ${name}_$index -boundary [get_attribute $rectangle bbox]
    incr index
  }
  if {!$index} {error "Missing SRAM channel placement blockages"}
  puts "SIMD_SRAM_CHANNEL_BLOCKAGES $index"
  set cells [simd_sram_region_cells $box]
  set count [sizeof_collection $cells]
  puts "SIMD_SRAM_PLACEMENT_EXCLUSION $box $count"
  flush stdout
  if {$count} {
    # A resumed checkpoint can predate the blockage. Clear old placements
    # in the region so that the coarse placer seeds them in eligible rows.
    if {[sizeof_collection [filter_collection $cells {physical_status != placed && physical_status != unplaced}]]} {
      error "Fixed or constrained logical cells occupy the SRAM placement exclusion"
    }
    set_attribute $cells physical_status unplaced
    create_placement -incremental -use_seed_locs -congestion
  }
}
proc simd_build_pg {macros} {
  global expected_macros pg_h pg_v pg_width pg_pitch
  global sram_pg_pin_layer sram_pg_strap_layer sram_pg_strap_width sram_pg_strap_pitch

  set mesh_blockage {}
  set rail_blockage {}
  if {$expected_macros > 0} {
    lassign [simd_sram_placement_box] lower upper
    lassign $lower x0 y0
    lassign $upper x1 y1
    # Extend the blockage below the core edge to suppress isolated strap ends.
    # Leave room at the upper edge for M1 to reach the first logic row.
    set mesh_region [list [list $x0 [expr {$y0-0.24}]] [list $x1 [expr {$y1-1.2}]]]
    set rail_region [list [list $x0 [expr {$y0-0.060}]] $upper]
    create_pg_region simd_macro_mesh_exclusion -polygon $mesh_region
    create_pg_region simd_macro_rail_exclusion -polygon $rail_region
    set mesh_blockage [list -blockage {{layers: M1 M2 M3}{pg_regions: simd_macro_mesh_exclusion}}]
    set rail_blockage [list -blockage {{layers: M0}{pg_regions: simd_macro_rail_exclusion}}]
  }

  set layers {}
  foreach {layer axis width pitch} {
    M1 vertical 0.037 4
    M2 horizontal 0.080 8
    M3 vertical 0.024 8
    M4 horizontal 0.160 12
    M5 vertical 0.160 12
    M6 horizontal 0.160 12
    M7 vertical 0.160 12
  } {
    set stripe [list [list ${axis}_layer: $layer] [list width: $width] \
      {spacing: interleaving} [list pitch: $pitch] {track_alignment: track}]
    # Keep the M1 ends until the separate rail-via pass ties them in.
    if {$layer eq "M1" && $expected_macros > 0} {lappend stripe {trim: false}}
    lappend layers $stripe
  }
  lappend layers \
    [list [list horizontal_layer: $pg_h] [list width: $pg_width] {spacing: interleaving} [list pitch: $pg_pitch]] \
    [list [list vertical_layer: $pg_v] [list width: $pg_width] {spacing: interleaving} [list pitch: $pg_pitch]]
  create_pg_mesh_pattern simd_mesh -layers $layers -via_rule {{intersection: adjacent}{via_master: default}}
  set_pg_strategy simd_mesh_strategy -core -pattern {{name: simd_mesh} {nets: {VDD VSS}}} \
    -extension {{layers: M1} {direction: T B} {stop: 0.120}} {*}$mesh_blockage
  create_pg_std_cell_conn_pattern simd_rails -layers {M0} -rail_mask {follow_pin follow_pin} -check_std_cell_drc true
  set_pg_strategy simd_rail_strategy -core -pattern {{name: simd_rails} {nets: {VDD VSS}}} {*}$rail_blockage
  if {$expected_macros > 0} {
    create_pg_macro_conn_pattern simd_macro_pg -pin_conn_type long_pin -direction horizontal \
      -pin_layers $sram_pg_pin_layer -layers $sram_pg_strap_layer -width $sram_pg_strap_width \
      -spacing minimum -pitch $sram_pg_strap_pitch
    set_pg_strategy simd_macro_strategy -macros $macros -pattern {{name: simd_macro_pg} {nets: {VDD VSS}}}
    set links [list \
      [list [list {strategies: simd_macro_strategy} [list layers: $sram_pg_strap_layer]] \
        {{strategies: simd_mesh_strategy}{layers: M5}} {via_master: default}] \
      [list [list {strategies: simd_macro_strategy} [list layers: $sram_pg_strap_layer]] \
        [list {macro_pins: all} [list layers: $sram_pg_pin_layer]] {via_master: default}]]
  } else {
    set links {
      {{{strategies: simd_rail_strategy}{layers: M0}} {{strategies: simd_mesh_strategy}{layers: M1}} {via_master: default}}
    }
  }
  set_pg_strategy_via_rule simd_mesh_links -via_rule $links
  compile_pg -via_rule simd_mesh_links
  # Check enclosure on the final clipped wire ends, after mesh construction.
  if {$expected_macros > 0} {create_pg_vias -nets {VDD VSS} -from_layers M0 -to_layers M1}
  foreach net {VDD VSS} {simd_supply_terminal $net $pg_v}
}
proc simd_audit_floorplan_connectivity {} {
  global out
  redirect -file $out/floorplan_pg_check.rpt {
    set floating [check_pg_connectivity -nets {VDD VSS} -check_std_cell_pins none -check_macro_pins all \
      -write_connectivity_file $out/floorplan_pg_connections.rpt]
  }
  set stream [open $out/floorplan_pg_check.rpt r]
  set summary [read $stream]
  close $stream
  set stream [open $out/floorplan_pg_connections.rpt r]
  set networks [regexp -all -inline -line {^ +Number of disjoint networks: [0-9]+$} [read $stream]]
  close $stream
  set counts {}
  foreach item $networks {lappend counts [lindex $item end]}
  if {[sizeof_collection $floating] || $counts ne {1 1} ||
      [regexp -line {^ +Number of floating [^:]+: [1-9][0-9]*$} $summary]} {
    error "Floorplan power grid is disconnected. See the floorplan PG connectivity reports."
  }
}
proc simd_remove_excluded_physical_cells {} {
  global expected_macros out tap left_boundary right_boundary
  if {!$expected_macros} {return}
  set box [simd_sram_placement_box]
  lassign [lindex $box 0] x0 y0
  lassign [lindex $box 1] x1 y1
  # A checkpoint may contain row-end cells and taps in the SRAM channels
  # reserved by the later hard blockage. Keep physical cells in logic rows.
  set cells [get_flat_cells -all -quiet -filter \
    "is_physical_only == true && \
     (ref_name == $tap || ref_name == $left_boundary || ref_name == $right_boundary) && \
     boundary_bounding_box.ll_x < $x1 && boundary_bounding_box.ur_x > $x0 && \
     boundary_bounding_box.ll_y < $y1 && boundary_bounding_box.ur_y > $y0"]
  puts "SIMD_REMOVED_EXCLUDED_PHYSICAL [sizeof_collection $cells]"
  if {[sizeof_collection $cells]} {
    redirect -file $out/removed_excluded_physical.rpt {query_objects $cells -truncate 0}
    remove_cells $cells
  }
}
proc simd_audit_placed_cells {{label placed} {repair 0}} {
  global out expected_macros
  set report $out/${label}_legality.rpt
  redirect -file $report {set violations [check_legality -cell_violation]}
  set count [sizeof_collection $violations]
  set repaired_cells {}
  if {$count && $repair} {
    file rename -force $report $out/${label}_legality_before_repair.rpt
    puts "SIMD_PLACEMENT_REPAIR $label $count"
    flush stdout
    set repaired_cells $violations
    if {$label eq "route_optimized"} {
      # Resize and placement optimization leave CTS buffers application-fixed.
      # Release only the clock-network cells that failed placement legality.
      set clock_buffers [filter_collection $violations {
        physical_status == application_fixed && is_clock_network_cell == true && is_combinational == true
      }]
      if {[sizeof_collection $clock_buffers]} {set_fixed_objects -unfix $clock_buffers}
    }
    legalize_placement -incremental
    redirect -file $report {set violations [check_legality -cell_violation]}
    set count [sizeof_collection $violations]
  }
  puts "SIMD_PLACED_LEGALITY $label $count"
  if {$count} {error "$label placement has $count legality violations"}
  if {$expected_macros} {
    set blockages [get_placement_blockages -quiet SIMD_SRAM_PLACEMENT_EXCLUSION_*]
    if {![sizeof_collection $blockages] ||
        [sizeof_collection [filter_collection $blockages {blockage_type != hard}]]} {
      error "Missing SRAM placement exclusion"
    }
    set cells [simd_sram_region_cells [simd_sram_placement_box]]
    puts "SIMD_SRAM_REGION_CELLS [sizeof_collection $cells]"
    if {[sizeof_collection $cells]} {error "Logical cells remain inside the SRAM placement exclusion"}
  }
  if {$label eq "route_optimized" && [sizeof_collection $repaired_cells]} {
    route_eco -cells $repaired_cells -open_net_driven true -reroute modified_nets_first_then_others \
      -max_detail_route_iterations 20
  }
}
proc simd_bound_legalization {} {
  # An impossible placement must not trigger an exhaustive search of the core.
  # The caller checks placement afterwards, including any cells left illegal.
  set_app_options -list {place.legalize.limit_legality_checks true place.legalize.max_legality_failures 5000}
  set enabled [get_app_option_value -name place.legalize.limit_legality_checks]
  set limit [get_app_option_value -name place.legalize.max_legality_failures]
  if {!$enabled || $limit != 5000} {error "Failed to configure bounded legalization"}
  puts "SIMD_LEGALIZATION_LIMIT $limit"
  flush stdout
}
proc simd_require_pt_eco_completion {report} {
  # eco_opt can return an empty Tcl result even on success. Its completion
  # banner can also follow tool errors, so check both parts of the log.
  set file [open $report r]
  set text [read $file]
  close $file
  if {![regexp -line {^Information: Completed eco_opt at } $text] ||
      [regexp -line {^[ \t]*(Error:|Fatal:|Internal error)} $text]} {
    error "PrimeTime ECO failed. Inspect $report and the scenario logs."
  }
}
if {$resume_from eq ""} {
if {$expected_macros > 0} {source $cdc_helper}
foreach rc $rc_specs {
  lassign $rc name path
  read_parasitic_tech -tlup $path -name $name
}
create_mode functional
foreach item $pvt_points {
  lassign $item name voltage temperature
  create_corner $name
  current_corner $name
  set_process_number 1
  set_voltage $voltage
  set_temperature $temperature
  set_parasitic_parameters -early_spec cbest_CCbest_T -late_spec cworst_CCworst_T
  create_scenario -mode functional -corner $name -name $name
  current_scenario $name
  read_sdc $sdc
  if {$expected_macros > 0} {simd_gray_constraints 1}
  set_max_transition 0.100 [current_design]
  set_scenario_status $name -setup true -hold true -max_transition true -max_capacitance true
}
initialize_floorplan -core_utilization $initial_utilization -macro_utilization 1 \
  -core_offset $core_offset -site_def unit
foreach track $colored_tracks {
  lassign $track layer axis pitch offset masks signal_route_masks
  if {abs([get_attribute [get_layers $layer] pitch] - $pitch) > 0.000001} {
    error "Configured routing pitch differs from native technology: $layer"
  }
  remove_tracks -layer $layer -dir X
  remove_tracks -layer $layer -dir Y
  create_track -layer $layer -space $pitch -dir $axis -relative_to core_area -offset $offset -mask_pattern $masks
}
set_attribute [get_site_defs] symmetry Y
set macros [get_cells -hierarchical -filter {is_hard_macro == true}]
if {[sizeof_collection $macros] != $expected_macros} {error "Native macro count differs before placement"}
if {$expected_macros > 0} {
  # Keep storage groups together, with at most four macros per column.
  # Geometry comes from the selected native LEF/NDM.
  set core_box [get_attribute [current_block] core_area_bbox]
  lassign [lindex $core_box 0] x0 y0
  lassign [lindex $core_box 1] x1 y1
  set x [expr {$x0 + $macro_channel}]
  foreach {group expected_count} {a 2 b 4 c 2 aggregates 8} {
    set cells [get_cells -hierarchical -filter "ref_name == $sram_native && full_name =~ */${group}/*"]
    if {[sizeof_collection $cells] != $expected_count} {error "Wrong native macro count in $group"}
    set y [expr {$y0 + $macro_channel}]
    set max_width 0
    set row 0
    foreach_in_collection cell [sort_collection $cells full_name] {
      set width [get_attribute $cell width]
      set height [get_attribute $cell height]
      if {$row == 4} {
        set x [expr {$x+$max_width+2*$macro_channel}]
        set y [expr {$y0+$macro_channel}]
        set row 0
        set max_width 0
      }
      if {$x+$width+$macro_channel > $x1 || $y+$height+$macro_channel > $y1} {
        error "Native macro placement exceeds core bounds: [get_object_name $cell]"
      }
      set_cell_location -coordinates [list $x $y] -orientation R0 $cell
      set_fixed_objects $cell
      create_keepout_margin -type hard -outer [list $macro_channel $macro_channel $macro_channel $macro_channel] $cell
      puts "SIMD_MACRO_PLACEMENT $group [get_attribute $cell full_name] [get_attribute $cell boundary_bbox]"
      set y [expr {$y+$height+2*$macro_channel}]
      set max_width [expr {max($max_width,$width)}]
      incr row
    }
    set x [expr {$x+$max_width+2*$macro_channel}]
  }
}
create_boundary_cells -left_boundary_cell $left_boundary -right_boundary_cell $right_boundary -prefix SIMD_BOUNDARY
create_tap_cells -lib_cell $tap -distance $tap_pitch -pattern stagger -prefix SIMD_TAP
create_net -power VDD
create_net -ground VSS
foreach {net kind} {VDD power VSS ground} {
  set port [create_port -direction inout -port_type $kind $net]
  connect_net -net $net $port
}
simd_connect_supply_pins
if {$expected_macros > 0 && [simd_audit_pg macro_pg_baseline]} {
  error "Native macro baseline contains unexpected spacing markers"
}
simd_build_pg $macros
set pg_errors [simd_audit_pg floorplan_pg]
if {$pg_errors} {error "Power grid has $pg_errors violations before placement"}
place_pins -self
simd_audit_floorplan_connectivity
simd_checkpoint floorplan
}
set post_route_resume [expr {$resume_from in {routed_initial route_optimized} ||
                            [string match route_eco_* $resume_from]}]
foreach track $colored_tracks {
  lassign $track layer axis pitch offset masks signal_route_masks
  if {$post_route_resume} {
    set masks $signal_route_masks
  } else {
    # Reapply the selected pin grid after reopening an older checkpoint.
    remove_tracks -layer $layer -dir X
    remove_tracks -layer $layer -dir Y
    create_track -layer $layer -space $pitch -dir $axis -relative_to core_area -offset $offset -mask_pattern $masks
  }
  set grid [get_tracks -filter "layer_name == $layer"]
  if {[sizeof_collection $grid] != 1 ||
      [lsort [get_attribute $grid mask_pattern]] ne [lsort $masks] ||
      abs([get_attribute $grid space] - $pitch) > 0.000001} {
    error "Missing or incorrect colored routing tracks: $layer"
  }
}
redirect -file $out/routing_tracks.rpt {report_tracks -significant_digits 6}
if {$resume_from in {"" floorplan initial_place initial_drc initial_opto final_place final_opto placed}} {
  simd_reserve_sram_region
}
if {$resume_from in {"" floorplan initial_place initial_drc initial_opto final_place final_opto placed}} {
  simd_remove_excluded_physical_cells
}
if {$resume_from in {"" floorplan}} {
place_opt -to initial_place
simd_checkpoint initial_place
}
if {$resume_from in {"" floorplan initial_place}} {
place_opt -from initial_drc -to initial_drc
simd_checkpoint initial_drc
}
if {$resume_from in {"" floorplan initial_place initial_drc}} {
place_opt -from initial_opto -to initial_opto
simd_checkpoint initial_opto
}
if {$resume_from in {"" floorplan initial_place initial_drc initial_opto final_place final_opto}} {
  set bounded [expr {$expected_macros > 0}]
  if {$bounded} {simd_bound_legalization}
  if {$resume_from ni {final_place final_opto}} {
    place_opt -from final_place -to final_place
    simd_checkpoint final_place
  }
  if {$resume_from ne "final_opto"} {
    simd_audit_placed_cells final_place $bounded
    place_opt -from final_opto -to final_opto
    simd_checkpoint final_opto
  }
  simd_audit_placed_cells placed $bounded
  if {$bounded} {
    reset_app_options {place.legalize.limit_legality_checks place.legalize.max_legality_failures}
  }
  simd_checkpoint placed
}
if {$resume_from in {"" floorplan initial_place initial_drc initial_opto final_place final_opto placed}} {
set_clock_routing_rules -clocks [all_clocks] -default_rule -min_routing_layer M6 -max_routing_layer M9
clock_opt -from build_clock -to route_clock
set_propagated_clock [all_clocks]
simd_checkpoint cts
}
if {!$post_route_resume} {
foreach track $colored_tracks {
  lassign $track layer axis pitch offset masks signal_route_masks
  if {$signal_route_masks eq $masks} {continue}
  # Keep the cell pin grid through placement and CTS. Signal routing uses
  # both track colors at the same pitch and origin.
  remove_tracks -layer $layer -dir $axis
  create_track -layer $layer -space $pitch -dir $axis -relative_to core_area -offset $offset -mask_pattern $signal_route_masks
  set grid [get_tracks -filter "layer_name == $layer"]
  if {[sizeof_collection $grid] != 1 || [llength [get_attribute $grid mask_pattern]] != [llength $signal_route_masks]} {
    error "Signal routing color pattern was not applied: $layer"
  }
}
redirect -file $out/signal_routing_tracks.rpt {report_tracks -significant_digits 6}
route_auto
simd_checkpoint routed_initial
}
if {$expected_macros > 0} {simd_bound_legalization}
if {$resume_from ne "route_optimized"} {
  puts "SIMD_ROUTE_OPT_BEGIN $route_optimizer"
  flush stdout
  if {$route_optimizer eq "pt_eco"} {
    # Use PrimeTime's independent ECO optimizer. Limit concurrent timing
    # workers because each worker loads the full design and parasitics.
    set_host_options -target PrimeTime -num_processes 2 -max_cores [expr {max(1,$jobs/2)}] localhost
    set clock_script $out/pt_eco_clocks.tcl
    set clock_file [open $clock_script w]
    # The exported scenario includes ideal network latency estimates. Keep
    # source latency and let PT compute the clock tree delay from parasitics.
    puts $clock_file {
      set clocks [all_clocks]
      if {![sizeof_collection $clocks]} {error "ECO scenario has no clocks"}
      remove_clock_latency $clocks
      set_propagated_clock $clocks
      foreach_in_collection clock $clocks {
        if {![get_attribute $clock propagated_clock]} {
          error "ECO clock is not propagated: [get_object_name $clock]"
        }
      }
      puts "SIMD_PT_ECO_PROPAGATED [sizeof_collection $clocks]"
    }
    close $clock_file
    # Use native TLU+ extraction during optimization. Final qualification
    # extracts the routed database independently with StarRC.
    set extraction_mode [get_app_option_value -name extract.starrc_mode]
    set_app_options -name extract.starrc_mode -value false
    # PrimeTime requires a dedicated worker per active scenario for ECO.
    # Run the eight PVT scenarios in pairs to bound peak resident memory.
    set active [get_scenarios -filter {active == true}]
    set current [get_object_name [current_scenario]]
    set pairs {{ssn40 ffn40} {ss0 ff0} {ss125 ff125} {tt25 tt85}}
    if {[lsort [get_object_name $active]] ne [lsort [concat {*}$pairs]]} {
      error "The PrimeTime ECO flow requires the eight qualified PVT scenarios"
    }
    set skip_pair [string match route_eco_* $resume_from]
    foreach pair $pairs {
      set pair_label [join $pair _]
      set checkpoint route_eco_$pair_label
      if {$skip_pair} {
        if {$checkpoint eq $resume_from} {set skip_pair 0}
        continue
      }
      set group [get_scenarios -exact $pair]
      set other [remove_from_collection $active $group]
      current_scenario [lindex $pair 0]
      set_scenario_status -active false $other
      set work $out/pt_eco/$pair_label
      file mkdir $work
      set_pt_options -pt_exec $pt_executable -work_dir $work -post_link_script $clock_script
      redirect -file $work/options.rpt {report_pt_options}
      puts "SIMD_PT_ECO_PAIR_BEGIN $pair"
      flush stdout
      set eco_report $work/eco_opt.rpt
      redirect -tee -file $eco_report {eco_opt -types {drc setup hold} -physical_mode open_site}
      check_pt_qor -reset
      set_scenario_status -active true $other
      current_scenario $current
      simd_require_pt_eco_completion $eco_report
      puts "SIMD_PT_ECO_PAIR_END $pair"
      flush stdout
      simd_checkpoint $checkpoint
    }
    set_app_options -name extract.starrc_mode -value $extraction_mode
  } elseif {$route_optimizer eq "route_opt"} {
    route_opt
  } else {
    error "Unknown post-route optimizer: $route_optimizer"
  }
  puts "SIMD_ROUTE_OPT_END $route_optimizer"
  flush stdout
  # Preserve the optimizer output before placement repair and filler routing.
  simd_checkpoint route_optimized
}
simd_audit_placed_cells route_optimized 1
create_stdcell_fillers -lib_cells $fillers -prefix SIMD_FILL
simd_connect_supply_pins
route_detail -incremental true -start_iteration 0 -max_number_iterations 10
simd_clear_drc_data
redirect -file $out/route_check.rpt {check_routes -report_all_open_nets true -check_from_user_shapes true -check_from_frozen_shapes true}
set route_errors [simd_count_drc_errors final_route]
simd_clear_drc_data
redirect -file $out/connectivity_check.rpt {check_lvs -checks all -max_errors 0 -check_child_cells true}
simd_clear_drc_data
redirect -file $out/pg_check.rpt {
  set floating_pg [check_pg_connectivity -check_macro_pins all -write_connectivity_file $out/pg_connections.rpt]
}
set pg_connection_errors [simd_count_drc_errors final_pg_connectivity]
redirect -file $out/legality.rpt {set illegal_cells [check_legality -cell_violation]}
set pg_errors [simd_audit_pg final_pg]
set drc_count [expr {$route_errors+$pg_connection_errors+$pg_errors}]
puts "SIMD_ROUTE_AUDIT $drc_count [sizeof_collection $floating_pg] [sizeof_collection $illegal_cells]"
redirect -file $out/qor.rpt {report_qor}
redirect -file $out/electrical.rpt {report_constraints -all_violators}
simd_checkpoint routed
write_verilog -exclude {physical_only_cells pg_objects} $out/routed.v
# The logical constraints are common to every PVT. PrimeTime selects each
# native library explicitly; do not export the current ICC2 corner into SDC.
write_sdc -exclude pvt -output $out/routed.sdc
write_def -include_tech_via_definitions $out/routed.def
write_gds -layer_map $stream_map -merge_files $gds_files $out/routed.gds
# Export LEF for extraction cross-checking and macro/pin geometry inspection.
write_lef $out/routed.lef
set_svf -off
