import glob, json, math, re
import torch

from environment import MazeEnv
from model import MazeCNN
from evaluate import evaluate, EvalMode
from maze_generation import build_fixed_eval_set
from maze_encodings import encode_as_2d_channels

# measures each warm-start rung BEFORE any RL. this is the sweep's x-axis, so every rung has to be
# scored on the same mazes -> BC step count is a bad proxy, quality moves in jumps
D, MAX_STEPS = 8, 60
TEST_SEED, NUM_MAZES = 999, 200 # same held-out set coverage.py uses, never the val set
STEPS = [100, 125, 175, 245, 320, 1300]

mazes = build_fixed_eval_set(D=D, num_mazes=NUM_MAZES, seed=TEST_SEED)
env = MazeEnv(D=D, max_steps=MAX_STEPS)
rows = []
for step in STEPS:
    model = MazeCNN(d=D, hidden_dim=128, in_channels=4)
    model.load_state_dict(torch.load(f"checkpoints/maze_CNN_s{step}.pth", map_location="cpu"), strict=False)
    model.eval()
    # N=32 rollouts per maze -> mean@1 is the same quantity as train_pass_1 at G=32, with low noise
    mean1 = evaluate(model, env, encode_as_2d_channels, mode=EvalMode.MEAN_K, N=32,
                     max_steps=MAX_STEPS, modeltype="CNN", fixed_mazes=mazes)
    # the greedy stats say HOW a rung fails: never stopping (timeout) vs stopping on the wrong cell
    greedy = evaluate(model, env, encode_as_2d_channels, mode=EvalMode.GREEDY,
                      max_steps=MAX_STEPS, modeltype="CNN", fixed_mazes=mazes, return_stats=True)
    rows.append({"step": step, "mean1": mean1, "greedy": greedy["rate"],
                 "wrong_stop": greedy["wrong_stop_frac"], "timeout": greedy["timeout_frac"]})
    print(f"s{step:5d} | mean@1 {mean1:5.1f} | greedy {greedy['rate']:5.1f} | "
          f"wrong stop {greedy['wrong_stop_frac']:.2f} | timeout {greedy['timeout_frac']:.2f}", flush=True)

with open("assets/ladder_probe.json", "w") as f:
    json.dump(rows, f, indent=2)
print("wrote assets/ladder_probe.json")

# closest rung to each target, compared as ratios because the sweep is on a log scale.
# rungs that stop on the wrong cell over 5% of the time are skipped: that failure mode favors GRPO
for target in (3, 6, 12, 25, 50, 75):
    best = min((r for r in rows if r["wrong_stop"] <= 0.05), key=lambda r: abs(math.log2(r["mean1"] / target)))
    print(f"target {target:2d}% -> s{best['step']} ({best['mean1']:.1f}%)")