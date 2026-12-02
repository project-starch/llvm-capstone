# dump.tcl <dcp> <out>: every primitive cell under ex_stage_i/rev_node, "NAME REF_NAME", one per line (read-only).
set dcp [lindex $argv 0]; set out [lindex $argv 1]
open_checkpoint $dcp
set cs [get_cells -hier -filter {NAME =~ */ex_stage_i/rev_node/* && IS_PRIMITIVE}]
set f [open $out w]
foreach c $cs { puts $f "[get_property NAME $c] [get_property REF_NAME $c]" }
close $f
puts "DUMPED [llength $cs] cells to $out"
