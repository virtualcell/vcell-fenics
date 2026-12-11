#!/bin/zsh
# Run a command in the pixi dev env with this worktree's src on the path (spike helper, ADR 028).
W=/Users/jimschaff/Documents/workspace/vcell-fenics/.claude/worktrees/agent-a5d32ceecf11d218a
export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
export PYTHONPATH=$W/src${PYTHONPATH:+:$PYTHONPATH}
exec pixi run --manifest-path $W/pyproject.toml -e dev "$@"
