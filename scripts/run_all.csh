#!/bin/csh
if ($#argv == 0) then
    echo "Usage: csh scripts/run_all.csh <quick|full> [extra_args...]"
    exit 2
endif
if ("$argv[1]" != "quick" && "$argv[1]" != "full") then
    echo "Usage: csh scripts/run_all.csh <quick|full> [extra_args...]"
    exit 2
endif
set script_dir = "$0:h"
if (! -d "$script_dir") set script_dir = "."
source "$script_dir/setup.csh"
if ($status != 0) exit $status
"$PYTHON" -m sentiment_project.run_pipeline "$argv[1]" preflight $argv[2-]
if ($status != 0) exit $status
csh "$PROJECT_ROOT/scripts/baseline.csh" "$argv[1]" $argv[2-]
if ($status != 0) exit $status
csh "$PROJECT_ROOT/scripts/lstm.csh" "$argv[1]" $argv[2-]
if ($status != 0) exit $status
csh "$PROJECT_ROOT/scripts/gru.csh" "$argv[1]" $argv[2-]
if ($status != 0) exit $status
csh "$PROJECT_ROOT/scripts/transformer.csh" "$argv[1]" $argv[2-]
if ($status != 0) exit $status
"$PYTHON" -m sentiment_project.run_pipeline "$argv[1]" report $argv[2-]
if ($status != 0) exit $status
