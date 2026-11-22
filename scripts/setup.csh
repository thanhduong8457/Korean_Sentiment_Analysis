#!/bin/csh
# Source from a script in this directory; return to the project root.
set script_dir = "$0:h"
if (! -d "$script_dir") set script_dir = "."
cd "$script_dir/.."
if ($status != 0) exit $status
setenv PROJECT_ROOT "$cwd"
setenv PYTHONPATH "$PROJECT_ROOT/Source/src"
setenv DATA_DIR "$PROJECT_ROOT/Source/data"
setenv RESULTS_DIR "$PROJECT_ROOT/Source/results"
if (! $?SENTIMENT_RUN_DIR) setenv SENTIMENT_RUN_DIR "$RESULTS_DIR/${argv[1]}_$$"
setenv CHECKPOINT_DIR "$SENTIMENT_RUN_DIR/checkpoints"
setenv LOG_DIR "$SENTIMENT_RUN_DIR"
if (! $?OMP_NUM_THREADS) setenv OMP_NUM_THREADS 4
if (! $?SENTIMENT_DEVICE) setenv SENTIMENT_DEVICE ""
if (! $?PYTHON) then
    if (-x "$HOME/miniconda3/envs/LSTM/bin/python") then
        setenv PYTHON "$HOME/miniconda3/envs/LSTM/bin/python"
    else
        setenv PYTHON python
    endif
endif
