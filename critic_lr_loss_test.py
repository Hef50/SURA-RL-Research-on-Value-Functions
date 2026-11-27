# GOAL: ANSWER What learning rate and what loss should the value function (critic) use
#
# same setup as critic_test.py (frozen policy, single-rollout labels, 64-rollout answer key), but here the
# architecture is fixed to the winner of that test (separate network started from the policy's weights)
# and the two things that vary are:
#   loss          -> bce | mse | mse_sig
#   learning rate -> 5e-5 up to 1e-2
# every (loss, lr) pair gets trained and scored, so the output is one loss x lr grid per checkpoint

import sys, os, json, time, random
import numpy as np, torch, torch.nn.functional as F

# sys.argv = the words typed after "python" -> ["critic_lr_loss_test.py", "."]
# so sys.argv[1] is the repo path. if nothing was typed after the file name, fall back to "." (current folder)
# os.path.abspath turns a relative path like "." into the full path, e.g. /content/SURA
REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
# sys.path = the list of folders python looks through when it hits an `import`
# insert(0, REPO) puts the repo at the FRONT of that list -> the three imports below load the repo's own
# environment.py / maze_encodings.py / model.py no matter which folder this script is run from
sys.path.insert(0, REPO)
from environment import MazeEnv, VecMazeEnv   # MazeEnv = one maze (used to generate mazes). VecMazeEnv = many mazes stepped at once
from maze_encodings import encode_batch       # turns mazes + agent + goal positions into the network's input tensor
from model import MazeCNN                     # the network. it has an actor branch (action logits) AND a critic branch (one value)

# ---------------- settings ----------------
# os.environ = the shell's environment variables, as a dict of strings
# os.environ.get("NAME", default) -> use the variable if it was set, otherwise the default
# this lets me override a setting from the shell without editing the file, e.g.
#   RUNGS=245 N_UPDATES=100 python critic_lr_loss_test.py .
# D = maze side length (8x8), MAX_STEPS = episode horizon. both match training
D, MAX_STEPS = 8, 60
# which frozen policies to test against. the number = how many behavior-cloning steps the checkpoint got,
# so a higher rung = a stronger policy. .split(",") turns the string "100,245,320" into ["100", "245", "320"]
RUNGS = os.environ.get("RUNGS", "100,245,320").split(",")      # warm-start checkpoints: about 3%, 25%, 50% success
# BS = batch size = how many labelled mazes the critic sees in one gradient update
BS = 256
# how many gradient updates each critic gets. int(...) bc environment variables always come in as strings
N_UPDATES = int(os.environ.get("N_UPDATES", 400))              # 400 x 256 = 102,400 labelled mazes
# answer key size: N_TEST held-out mazes, each rolled out TEST_REPS times
# more reps = a more precise "true" success rate per maze, but more rollouts to pay for
N_TEST, TEST_REPS = int(os.environ.get("N_TEST", 1000)), int(os.environ.get("TEST_REPS", 64))
# every (loss, lr) pair is trained once per seed and the scores are averaged -> one lucky run can't decide it
SEEDS = (0, 1)                                                 # each seed shuffles the order of the labelled stream
# the learning rates to try. 5e-5 = 0.00005
# the lr grid spans 200x. the question from the advisor notes was "slightly higher than the policy's?"
# -> so the grid starts AT the policy's lr and goes up from there
LRS = (5e-5, 2e-4, 1e-3, 3e-3, 1e-2)                           # 5e-5 is the policy's own learning rate
# the three ways to train the critic's single output number:
# bce     = output is a logit, loss is cross-entropy against the 0/1 label
# mse     = output IS the prediction, plain regression against the 0/1 label (what most people use for V)
# mse_sig = squash the output through a sigmoid first, then regression -> prediction stays in [0, 1]
LOSSES = ("bce", "mse", "mse_sig")                             # cross-entropy | regression on raw output | regression through a sigmoid
# only used to print each lr as a multiple of the policy's, e.g. 3e-3 shows up as (x60)
POLICY_LR = 5e-5
# __file__ = this script's own path. dirname(abspath(...)) = the folder it sits in
# -> the cached rollouts and the results json get saved next to this file
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
# where the tensors + networks live. "cuda" = the GPU (Colab), otherwise fall back to the CPU (laptop)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_mazes(n, seed):
    # generates n random mazes with the same generator training uses
    # returns M: (n, D, D) wall grids, S: (n, 2) start cells, G: (n, 2) goal cells
    # seeding first -> the same seed always gives the same mazes, so reruns are comparable
    # both generators get seeded bc the maze code draws from python's random AND numpy's
    random.seed(seed)
    np.random.seed(seed)
    env = MazeEnv(D=D, max_steps=MAX_STEPS)
    # np.empty = allocate the arrays up front without filling them in, the loop below fills every slot
    # int8 is enough for walls (just 0 or 1). positions are (row, col) pairs so they're (n, 2)
    M = np.empty((n, D, D), np.int8)
    S = np.empty((n, 2), np.int64)
    G = np.empty((n, 2), np.int64)
    for i in range(n):
        env.reset() # reset() builds a brand new maze + start + goal
        M[i] = env.maze        # (D, D) grid, 1 = wall, 0 = open
        S[i] = env.agent_pos   # where the agent starts
        G[i] = env.goal_pos    # where it has to STOP
    return M, S, G


def enc(M, S, G, t=0):
    # mazes -> network input: (N, 4, D, D) float tensor (walls, agent, goal, time channel)
    # t=0 by default bc the critic only ever looks at the START state, before any move
    # encode_batch returns a numpy array, torch.from_numpy wraps it as a tensor (no copy)
    return torch.from_numpy(encode_batch(M, S, G, t=t, max_steps=MAX_STEPS))


# @torch.no_grad() = a decorator: everything inside the function runs with gradient tracking OFF
# the policy is frozen, we only sample from it -> no gradients needed, so this is faster + lighter on memory
@torch.no_grad()
def rollout(policy, M, S, G, chunk=32768):
    # one sampled episode per row from the frozen policy -> success (N,) of 0/1
    # to get 64 attempts on the same maze, the caller just repeats that maze 64 times in M
    # chunk = how many episodes run at once, so a huge batch doesn't blow up memory
    out = [] # one success array per chunk, glued together at the end
    for i in range(0, len(M), chunk):
        # M[i:i + chunk] = the next slice of up to `chunk` mazes. VecMazeEnv steps all of them in lockstep
        venv = VecMazeEnv(M[i:i + chunk], S[i:i + chunk], G[i:i + chunk], MAX_STEPS)
        reached = np.zeros(venv.N, bool) # did each episode end with STOP on the goal. starts all False
        for t in range(MAX_STEPS):
            # venv.done = True for episodes that already ended. ~ = element-wise NOT
            # np.flatnonzero gives the INDICES where that's True -> idx = which episodes are still running
            idx = np.flatnonzero(~venv.done)
            if idx.size == 0:
                break # everything finished early, no point stepping further
            # only the still-running episodes go through the network (venv.mazes[idx] picks just those rows)
            # .to(dev) moves the input to the GPU. need_critic=False skips the value branch, we only want actions
            # the network returns (action logits, value) -> [0] takes the logits, shape (running, 5)
            logits = policy(enc(venv.mazes[idx], venv.agent[idx], venv.goal[idx], t).to(dev), need_critic=False)[0]
            # the env wants one action for EVERY episode, including finished ones
            # so start with a dummy action 0 everywhere, the env ignores actions for done rows
            actions = np.zeros(venv.N, np.int64)
            # softmax(logits, -1) -> probabilities over the 5 actions (-1 = along the last axis)
            # torch.multinomial(probs, 1) -> SAMPLE one action per row (stochastic, same as training, not argmax)
            # .squeeze(1) drops the extra dim (running, 1) -> (running,). .cpu().numpy() brings it back for the env
            actions[idx] = torch.multinomial(torch.softmax(logits, -1), 1).squeeze(1).cpu().numpy()
            # step every env once. r = reward per episode this step, _ = the done flags (not needed here)
            r, _ = venv.step(actions)
            # reward is 1 only on a successful STOP at the goal. |= is "or-equals": keeps it True once it's True
            reached |= (r == 1.0)
        out.append(reached)
    # glue the chunks back into one (N,) array. float32 so it can be used directly as a 0.0 / 1.0 label
    return np.concatenate(out).astype(np.float32)


def get_data(rung, policy):
    # builds (or loads) the two datasets for one checkpoint:
    #   training stream: BS * N_UPDATES mazes, ONE rollout each -> label y is just 0 or 1
    #   answer key:      N_TEST other mazes, TEST_REPS rollouts each -> grid (N_TEST, TEST_REPS) of 0/1
    # same cache file as critic_test.py, so the rollouts are reused if that test already ran in this folder
    # the sizes are part of the file name -> changing N_UPDATES / N_TEST makes a new file instead of reusing a wrong one
    path = os.path.join(OUT_DIR, f"critic_test_data_s{rung}_{N_UPDATES}_{N_TEST}x{TEST_REPS}.npz")
    if os.path.exists(path):
        # np.load on an .npz gives a lazy file object, dict(...) pulls all the arrays into memory
        return dict(np.load(path))
    t0 = time.time() # start the stopwatch
    # different seeds -> the test mazes are not the training mazes, so the score is on mazes the critic never saw
    M, S, G = make_mazes(BS * N_UPDATES, seed=1)
    tM, tS, tG = make_mazes(N_TEST, seed=2)
    y = rollout(policy, M, S, G) # (BS * N_UPDATES,) one noisy 0/1 label per maze
    # np.repeat(x, TEST_REPS, 0) -> each test maze appears TEST_REPS times in a row (axis 0 = along the maze axis)
    # rollout gives one flat array of N_TEST * TEST_REPS results, reshape folds it into one row of attempts per maze
    grid = rollout(policy, np.repeat(tM, TEST_REPS, 0), np.repeat(tS, TEST_REPS, 0), np.repeat(tG, TEST_REPS, 0)).reshape(N_TEST, TEST_REPS)
    # bundle everything in one dict. t-prefixed keys = the test (answer key) mazes
    Z = dict(M=M, S=S, G=G, y=y, tM=tM, tS=tS, tG=tG, grid=grid)
    # **Z unpacks the dict into keyword args, so each array is stored under its own name. compressed = smaller file
    np.savez_compressed(path, **Z)
    # flush=True -> print right away instead of buffering, so progress shows up live in Colab
    print(f"  data for s{rung}: {len(y)} labelled mazes, {N_TEST} x {TEST_REPS} answer key | {time.time() - t0:.0f}s", flush=True)
    return Z


def to_p(raw, loss):
    # raw network output -> a probability in [0, 1], matching how each loss treats the output
    # mse: the raw number is already the prediction, just clip it into range (.clamp)
    # bce / mse_sig: the raw number is a logit, sigmoid turns it into a probability
    return raw.clamp(0.0, 1.0) if loss == "mse" else torch.sigmoid(raw)


def train_and_score(loss, lr, seed, policy_sd, X, Y, X_test, p_true):
    # trains ONE critic with this loss + lr, returns (correlation with the answer key, its average prediction)
    # X: (BS * N_UPDATES, 4, D, D) start states, Y: their 0/1 labels
    # X_test: (N_TEST, 4, D, D) held-out start states, p_true: (N_TEST,) their true success rates
    # policy_sd = the policy checkpoint's "state dict" = a dict of layer name -> saved weights
    torch.manual_seed(seed) # seeds torch's random generator, which is what randperm below draws from
    # the critic = a full MazeCNN, same shape as the policy network
    model = MazeCNN(d=D, hidden_dim=128, in_channels=4)
    # copy the policy's weights in -> the critic starts out already knowing the policy's maze features
    # strict=False -> load every layer that matches and don't crash if the checkpoint is missing some
    model.load_state_dict(policy_sd, strict=False)
    model.to(dev)
    # Adam over ALL of the critic's weights, at the learning rate being tested
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # the network init is identical for both seeds (it's a copy of the policy), so the seed's only job is
    # to shuffle which mazes land in which update -> that's the run-to-run variation
    # randperm(n) = the numbers 0..n-1 in a random order
    order = torch.randperm(len(Y))
    for u in range(N_UPDATES):
        # slice out this update's 256 indices from the shuffled order -> each maze is used exactly once
        b = order[u * BS:(u + 1) * BS]
        # forward pass on those mazes' start states. need_critic=True turns the value branch on
        # the network returns (logits, value) -> [1] takes the value, shape (256, 1). .view(-1) flattens it to (256,)
        raw = model(X[b].to(dev), need_critic=True)[1].view(-1)
        y = Y[b].to(dev) # the matching 0/1 labels
        # pick the loss:
        #   bce     -> binary_cross_entropy_with_logits applies the sigmoid itself, so it takes the raw logit
        #   mse     -> squared error between the raw output and the label
        #   mse_sig -> squared error between sigmoid(raw output) and the label
        l = (F.binary_cross_entropy_with_logits(raw, y) if loss == "bce" else
             F.mse_loss(raw, y) if loss == "mse" else F.mse_loss(torch.sigmoid(raw), y))
        opt.zero_grad() # clear the gradients left over from the previous update
        l.backward()    # backprop: compute d(loss)/d(weight) for every weight
        opt.step()      # nudge every weight using those gradients
    model.eval() # switch to eval mode (no effect on this network's math, just the standard habit before scoring)
    with torch.no_grad(): # scoring only, no gradients needed
        # predict a success probability for each of the held-out mazes. .cpu().numpy() -> back to a numpy array
        v = to_p(model(X_test.to(dev), need_critic=True)[1].view(-1), loss).cpu().numpy()
    # a critic that blew up (nan) or predicts one constant for every maze knows nothing -> score 0
    # np.isfinite catches nan / inf (a too-high lr can make the weights explode)
    # v.std() > 1e-8 catches "same number for every maze", where correlation is undefined (divide by zero)
    ok = np.isfinite(v).all() and v.std() > 1e-8
    # first return value = correlation between predicted and true success rate across the test mazes
    #   np.corrcoef gives a 2x2 matrix, [0, 1] is the correlation between the two inputs
    #   1.0 = ranks the mazes perfectly, 0 = knows nothing
    # second return value = mean prediction over the test mazes. it should land near the policy's real
    # success rate. if it's way off, the critic is miscalibrated even if the correlation looks fine
    # (nan_to_num turns any nan into 0 so the mean is still a number)
    return (float(np.corrcoef(v, p_true)[0, 1]) if ok else 0.0), float(np.nan_to_num(v).mean())


# ---------------- main loop: one loss x lr grid per checkpoint ----------------
results = {} # everything that gets saved to the json at the end
print(f"device {dev} | repo {REPO}", flush=True)
for rung in RUNGS:
    # load the frozen policy for this rung
    # torch.load reads the saved weights. map_location="cpu" = load onto the CPU first, works with or without a GPU
    policy_sd = torch.load(os.path.join(REPO, "checkpoints", f"maze_CNN_s{rung}.pth"), map_location="cpu")
    policy = MazeCNN(d=D, hidden_dim=128, in_channels=4)
    policy.load_state_dict(policy_sd, strict=False)
    policy.to(dev).eval() # move to the GPU + eval mode. this network never gets trained in this file
    # rollouts for this checkpoint (or the cached copy)
    Z = get_data(rung, policy)
    # encode everything once up front so the training loops don't redo it
    # X = training start states, Y = their single-rollout labels, X_test = the answer key mazes' start states
    X, Y, X_test = enc(Z["M"], Z["S"], Z["G"]), torch.from_numpy(Z["y"]), enc(Z["tM"], Z["tS"], Z["tG"])
    grid = Z["grid"] # (N_TEST, TEST_REPS) of 0/1
    # .mean(1) = average across axis 1 (the attempts) -> fraction of the 64 attempts that solved each maze
    p_true = grid.mean(1)
    h = TEST_REPS // 2 # half the attempts (// = integer division)
    # ceiling = best correlation a PERFECT critic could score, since the answer key is itself noisy
    # how: split each maze's attempts into two halves (first h columns, last h columns) and correlate
    # the two halves' success rates -> rel. if the halves disagree a lot, the key is noisy
    rel = np.corrcoef(grid[:, :h].mean(1), grid[:, h:].mean(1))[0, 1]
    # Spearman-Brown: 2*rel / (1 + rel) = how reliable the FULL 64-attempt key is given the half-vs-half agreement
    # sqrt of that = the max correlation any predictor can have with the key
    ceiling = float(np.sqrt(2 * rel / (1 + rel)))
    print(f"\n=== policy s{rung}: success {100 * p_true.mean():.1f}% | best possible correlation {ceiling:.2f} ===", flush=True)
    print("correlation with the true success rate, mean of 2 seeds (in brackets: the critic's average prediction, in %)", flush=True)
    # header row: each lr plus how many times the policy's lr it is, e.g. lr 0.003 (x60)
    # "".join(...) glues the per-lr pieces into one string. :<7g = left-aligned, 7 wide, compact number format
    print(f"{'loss':8s}" + "".join(f"lr {lr:<7g} (x{lr / POLICY_LR:<4g})  " for lr in LRS), flush=True)
    for loss in LOSSES:
        row = f"{loss:8s}" # start the printed row with the loss name, padded to 8 characters
        for lr in LRS:
            # train + score this (loss, lr) once per seed -> runs = [(corr, mean prediction), (corr, mean prediction)]
            runs = [train_and_score(loss, lr, s, policy_sd, X, Y, X_test, p_true) for s in SEEDS]
            # r[0] = the correlation, r[1] = the mean prediction
            # c = mean correlation over the seeds, vm = mean prediction over the seeds
            c, vm = float(np.mean([r[0] for r in runs])), float(np.mean([r[1] for r in runs]))
            # keep the average AND each seed's own number, so the json shows how much the seeds disagree
            results[f"s{rung} {loss} lr{lr:g}"] = {"corr": c, "corr_seeds": [r[0] for r in runs], "v_mean": vm}
            # add this cell to the row: correlation, then the average prediction in % in brackets
            row += f"{c:5.2f} [{100 * vm:4.1f}]          "
        print(row, flush=True) # one printed row per loss, one cell per lr
    # also store the checkpoint's own numbers so the json is readable without the printed output
    results[f"s{rung} meta"] = {"success": float(p_true.mean()), "ceiling": ceiling}

# everything also goes to a json so the numbers survive after the Colab output is gone
out = os.path.join(OUT_DIR, "critic_lr_loss_results.json")
json.dump(results, open(out, "w"), indent=1) # indent=1 -> one entry per line, readable in a text editor
print(f"\nsaved {out}")
