# EmberSolver — a two-phase Rubik's Cube solver

A Rubik's Cube solver for make.fun's "Build the best Rubik's Cube solver" bounty ($175 in USDC).

`main.ts` (Node 22, no dependencies) reads every instance under `/input` (`<id>/cube.txt`, a
54-letter facelet string in Kociemba's order) and writes `<id>/solution.txt`: a move string in the
half-turn metric that solves the cube.

Method: Kociemba's two-phase algorithm over cubie coordinates (twist / flip / slice position in
phase 1; corner permutation / UD-edge permutation / slice permutation in phase 2) with BFS pruning
tables for both phases, plus an iterative-deepening outer loop that re-searches with a length limit
one below the best solution so far (the min2phase idea) until a deterministic node budget is spent.
All budgets are node counts, never the clock, so two runs on the same input are byte-identical.

Run locally on the kit's practice set:

    MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
