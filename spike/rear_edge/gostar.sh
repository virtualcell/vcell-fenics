#!/bin/zsh
# SPIKE: gostar.sh H DT T_FINAL TAG [--entropy] [--akima-slide]
W=/Users/jimschaff/Documents/workspace/vcell-fenics/.claude/worktrees/agent-a42b94ebba17cdc10
R=/private/tmp/claude-504/-Users-jimschaff-Documents-workspace-vcell-fenics-fem-column/45cc84ab-7ee5-463d-b740-c915ffdc8e20/scratchpad/rear_edge
h=$1; dt=$2; tf=$3; tag=$4; shift 4
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk FI_PROVIDER=tcp PYTHONPATH=$W/src OMP_NUM_THREADS=1
/Users/jimschaff/Documents/workspace/vcell-fenics/.pixi/envs/dev/bin/python $W/spike/rear_edge/star.py $h $dt $tf $R/$tag.json "$@" > $R/$tag.log 2>&1
tail -2 $R/$tag.log
