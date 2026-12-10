#!/bin/zsh
# SPIKE: run one E4 case. go.sh CASE H DT T_FINAL TAG [extra args...]
W=/Users/jimschaff/Documents/workspace/vcell-fenics/.claude/worktrees/agent-a42b94ebba17cdc10
R=/private/tmp/claude-504/-Users-jimschaff-Documents-workspace-vcell-fenics-fem-column/45cc84ab-7ee5-463d-b740-c915ffdc8e20/scratchpad/rear_edge
mkdir -p $R
case=$1; h=$2; dt=$3; tf=$4; tag=$5; shift 5
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk FI_PROVIDER=tcp PYTHONPATH=$W/src OMP_NUM_THREADS=1
/Users/jimschaff/Documents/workspace/vcell-fenics/.pixi/envs/dev/bin/python $W/spike/rear_edge/run.py $case $h $dt $tf $R/$tag.json "$@" > $R/$tag.log 2>&1
tail -1 $R/$tag.log
