#!/bin/sh
set -eu
src=$(CDPATH='' cd "$(dirname "$0")" && pwd)
ref=$src/../../reduction/packer
iverilog -g2012 -s tb -Dfunctional -o meter gates.v "$PDK/ics55_LLSC_H7CR.v" "$src/tb.sv"
for p in 138 150 160 196;do
   d="period$p"
   mkdir "$d"
   (
      cd "$d"
      cp ../opt.odb ../packer.sdc .
      w=$((p-34))
      if [ "$w" -gt 114 ];then w=114;fi
      for mode in quiet random late;do
          vvp ../meter "+mode=$mode" "+period=$p" "+wait=$w" +dump > "$mode.check"
          grep '^PASS' "$mode.check"
      done
      sed 's/quiet random aligned late small zeros/quiet random late/' "$ref/measure.tcl" > measure.tcl
      set -- "$PDK"/liberty/*_tt_*lib
      LIB=$1 FF=100 "$OR_BIN" -threads 1 -no_init -exit measure.tcl > tt.100.full 2>&1 || { tail -10 tt.100.full;exit 1; }
   ) &
   eval "pid$p=\$!"
done
for pid in "$pid138" "$pid150" "$pid160" "$pid196";do wait "$pid";done
