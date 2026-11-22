#!/bin/csh
if ($#argv == 0) then
    echo "Usage: csh scripts/transformer.csh <quick|full> [extra_args...]"
    exit 2
endif
if ("$argv[1]" != "quick" && "$argv[1]" != "full") then
    echo "Usage: csh scripts/transformer.csh <quick|full> [extra_args...]"
    exit 2
endif
set script_dir = "$0:h"
if (! -d "$script_dir") set script_dir = "."
source "$script_dir/setup.csh"
if ($status != 0) exit $status
"$PYTHON" -m sentiment_project.run_pipeline "$argv[1]" transformer $argv[2-]
if ($status != 0) exit $status
