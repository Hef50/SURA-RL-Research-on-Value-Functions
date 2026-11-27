# GOAL: ANSWER Which kind of value function predicts "will the current policy solve this maze?" best
#
# For each frozen policy checkpoint:
#   1. label a stream of fresh mazes with ONE rollout each (success 0/1)  -> what a critic sees during training
#   2. roll out 1000 other mazes 64 times each                            -> answer key: true success rate per maze
#   3. train each critic variant on the stream, score it by correlation with the answer key
#
# the policy is FROZEN the whole time -> the critic has a fixed target, so any difference between
# variants comes from the critic design and not from the policy moving around under it
import sys, os, json, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

# first command line arg = where the repo lives. default "." = the folder we're run from
REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
sys.path.insert(0, REPO) # so the imports below find the repo's own files
from environment import MazeEnv, VecMazeEnv
from maze_encodings import encode_batch
from model import MazeCNN

# ---------------- settings ----------------
# os.environ.get("NAME", default) -> lets me override a setting from the shell without editing the file
# e.g.  RUNGS=245 N_UPDATES=100 python critic_test.py .   for a quick pass on one checkpoint
D, MAX_STEPS = 8, 60 # same maze size + horizon as training
RUNGS = os.environ.get("RUNGS", "100,245,320").split(",")      # warm-start checkpoints: about 3%, 25%, 50% success
BS = 256                                                       # labelled mazes per critic update
N_UPDATES = int(os.environ.get("N_UPDATES", 400))              # 400 x 256 = 102,400 labelled mazes
# answer key size: N_TEST held-out mazes, each rolled out TEST_REPS times
N_TEST, TEST_REPS = int(os.environ.get("N_TEST", 1000)), int(os.environ.get("TEST_REPS", 64))
SEEDS = (0, 1) # every variant gets trained twice, with a different random init each time
OUT_DIR = os.path.dirname(os.path.abspath(__file__)) # outputs get saved next to this file
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU on Colab, CPU on the laptop

# the critic designs being compared -> (architecture, loss, learning rates to try)
# each row is trained at every lr listed and the best one is what gets reported,
# so no design loses just because it got a bad learning rate
VARIANTS = [
    ("sep_init", "bce", (1e-3, 3e-3)),     # separate network, started as a copy of the policy weights
    ("sep",      "bce", (1e-3, 3e-3)),     # separate network, random start
    ("head",     "bce", (1e-3, 3e-3)),     # new 4096 -> 128 -> 1 head on the policy's FROZEN conv features
    ("linear",   "bce", (1e-3, 1e-2)),     # one linear layer on the policy's FROZEN 128-unit hidden layer
    ("sep_init", "mse", (1e-3, 3e-3)),     # same as row 1 but plain regression on the raw output
]


def make_mazes(n, seed):
    # generates n random mazes with the same generator training uses
    # returns M: (n, D, D) wall grids, S: (n, 2) start cells, G: (n, 2) goal cells
    # seeding first -> the same seed always gives the same mazes, so reruns are comparable
    random.seed(seed)
    np.random.seed(seed)
    env = MazeEnv(D=D, max_steps=MAX_STEPS)
    # np.empty = allocate the arrays up front, the loop below fills every slot
    M = np.empty((n, D, D), np.int8)
    S = np.empty((n, 2), np.int64)
    G = np.empty((n, 2), np.int64)
    for i in range(n):
        env.reset() # reset() builds a brand new maze + start + goal
        M[i] = env.maze
        S[i] = env.agent_pos
        G[i] = env.goal_pos
    return M, S, G


def enc(M, S, G, t=0):
    # mazes -> network input: (N, 4, D, D) float tensor (walls, agent, goal, time channel)
    # t=0 by default bc the critic only ever looks at the START state, before any move
    return torch.from_numpy(encode_batch(M, S, G, t=t, max_steps=MAX_STEPS))


@torch.no_grad() # no gradients anywhere in here -> the policy is frozen, we only sample from it
def rollout(policy, M, S, G, chunk=32768):
    # one sampled episode per row from the frozen policy -> success (N,) of 0/1
    # to get 64 attempts on the same maze, the caller just repeats that maze 64 times in M
    # chunk = how many episodes run at once, so a huge batch doesn't blow up memory
    out = []
    for i in range(0, len(M), chunk):
        venv = VecMazeEnv(M[i:i + chunk], S[i:i + chunk], G[i:i + chunk], MAX_STEPS)
        reached = np.zeros(venv.N, bool) # did each episode end with STOP on the goal
        for t in range(MAX_STEPS):
            # indices of the episodes still running. ~ = element-wise NOT
            idx = np.flatnonzero(~venv.done)
            if idx.size == 0:
                break # everything finished early
            # only the still-running episodes go through the network -> saves a lot of compute late in the episode
            # [0] = the action logits (the policy's second output is the value head, not needed here)
            logits = policy(enc(venv.mazes[idx], venv.agent[idx], venv.goal[idx], t).to(dev), need_critic=False)[0]
            # finished episodes get a dummy action 0, the env ignores actions for done rows
            actions = np.zeros(venv.N, np.int64)
            # sample one action per running episode from softmax(logits) -> same stochastic policy as training
            actions[idx] = torch.multinomial(torch.softmax(logits, -1), 1).squeeze(1).cpu().numpy()
            r, _ = venv.step(actions)
            # reward is 1 only on a successful STOP at the goal. |= keeps it True once it's True
            reached |= (r == 1.0)
        out.append(reached)
    return np.concatenate(out).astype(np.float32)


def get_data(rung, policy):
    # builds (or loads) the two datasets for one checkpoint:
    #   training stream: BS * N_UPDATES mazes, ONE rollout each -> label y is just 0 or 1
    #   answer key:      N_TEST other mazes, TEST_REPS rollouts each -> grid (N_TEST, TEST_REPS) of 0/1
    # the rollouts are the slow part, so the result is cached to an .npz and reused on the next run
    path = os.path.join(OUT_DIR, f"critic_test_data_s{rung}_{N_UPDATES}_{N_TEST}x{TEST_REPS}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    t0 = time.time()
    # different seeds -> the test mazes are not the training mazes, so the score is on mazes the critic never saw
    M, S, G = make_mazes(BS * N_UPDATES, seed=1)
    tM, tS, tG = make_mazes(N_TEST, seed=2)
    y = rollout(policy, M, S, G) # (BS * N_UPDATES,) one noisy 0/1 label per maze
    # np.repeat(x, TEST_REPS, 0) -> each test maze appears TEST_REPS times in a row,
    # so reshape(N_TEST, TEST_REPS) gives one row of attempts per maze
    grid = rollout(policy, np.repeat(tM, TEST_REPS, 0), np.repeat(tS, TEST_REPS, 0), np.repeat(tG, TEST_REPS, 0)).reshape(N_TEST, TEST_REPS)
    Z = dict(M=M, S=S, G=G, y=y, tM=tM, tS=tS, tG=tG, grid=grid)
    np.savez_compressed(path, **Z)
    print(f"  data for s{rung}: {len(y)} labelled mazes, {N_TEST} x {TEST_REPS} answer key | {time.time() - t0:.0f}s", flush=True)
    return Z


class Critic(nn.Module):
    # one class covers all four architectures, `arch` picks which:
    #   "sep"      -> its own full network, random weights
    #   "sep_init" -> its own full network, weights copied from the policy (the "twin")
    #   "head"     -> the policy's conv layers, frozen, + a NEW trainable 4096 -> 128 -> 1 head
    #   "linear"   -> the policy's conv layers + fc1, frozen, + ONE new trainable linear layer 128 -> 1
    # output is always one raw number per maze (a logit for bce, the prediction itself for mse)
    def __init__(self, arch, policy_sd):
        # policy_sd = the policy checkpoint's state dict (its saved weights)
        super().__init__()
        self.arch = arch
        self.net = MazeCNN(d=D, hidden_dim=128, in_channels=4)
        if arch != "sep":
            # strict=False -> load whatever layers match and don't crash on any that are missing
            self.net.load_state_dict(policy_sd, strict=False)        # start from / read the policy's features
        if arch in ("head", "linear"):
            # requires_grad_(False) = these weights never get updated, they stay exactly the policy's
            for p in self.net.parameters():
                p.requires_grad_(False)                              # the policy's layers stay frozen
        if arch == "head":
            # 64 channels * D * D cells = 4096 flattened conv features
            self.fc = nn.Linear(64 * D * D, 128)
            self.out = nn.Linear(128, 1)
        if arch == "linear":
            self.out = nn.Linear(128, 1)

    def forward(self, x):
        n = self.net
        if self.arch in ("sep", "sep_init"):
            # separate network -> just use MazeCNN's own critic branch (conv -> fc_critic -> value_head)
            # [1] = the value output, .view(-1) flattens (N, 1) to (N,)
            return n(x, need_critic=True)[1].view(-1)
        # shared-features variants -> run the policy's layers by hand to grab the intermediate features
        # no_grad bc those layers are frozen, only the new layers below learn
        with torch.no_grad():
            feat = n.relu2(n.conv2(n.relu1(n.conv1(x)))).view(x.size(0), -1) # (N, 4096) conv features
            hid = n.relu3(n.fc1(feat)) # (N, 128) the policy's hidden layer, right before its action logits
        # "head" reads the conv features through its own 2 layers, "linear" reads the hidden layer directly
        return (self.out(F.relu(self.fc(feat))) if self.arch == "head" else self.out(hid)).view(-1)


def train_and_score(arch, loss, lr, seed, policy_sd, X, Y, X_test, p_true):
    # trains ONE critic on the labelled stream, returns its correlation with the answer key
    # X: (BS * N_UPDATES, 4, D, D) start states, Y: their 0/1 labels
    # X_test: (N_TEST, 4, D, D) held-out start states, p_true: (N_TEST,) their true success rates
    torch.manual_seed(seed) # controls the random init of any new layers
    model = Critic(arch, policy_sd).to(dev)
    # only hand the optimizer the weights that are allowed to learn (frozen ones are skipped)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for u in range(N_UPDATES):
        # each update sees the NEXT 256 mazes -> every maze is used exactly once, like online training
        x, y = X[u * BS:(u + 1) * BS].to(dev), Y[u * BS:(u + 1) * BS].to(dev)
        raw = model(x)
        # bce: raw is a logit, sigmoid(raw) = predicted probability of success
        # mse: raw itself is the prediction, plain regression onto the 0/1 label
        l = F.binary_cross_entropy_with_logits(raw, y) if loss == "bce" else F.mse_loss(raw, y)
        opt.zero_grad()
        l.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        raw = model(X_test.to(dev))
        # turn the raw output into a probability in [0, 1] the same way the loss treated it
        v = (torch.sigmoid(raw) if loss == "bce" else raw.clamp(0.0, 1.0)).cpu().numpy()
    # score = correlation between predicted and true success rate across the 1000 test mazes
    # 1.0 = ranks the mazes perfectly, 0 = knows nothing
    # if the critic predicts the same number for every maze (std ~ 0) corrcoef would be nan -> call that 0
    return float(np.corrcoef(v, p_true)[0, 1]) if v.std() > 1e-8 else 0.0


# ---------------- main loop: one table per checkpoint ----------------
results = {}
print(f"device {dev} | repo {REPO}", flush=True)
for rung in RUNGS:
    # load the frozen policy for this rung
    policy_sd = torch.load(os.path.join(REPO, "checkpoints", f"maze_CNN_s{rung}.pth"), map_location="cpu")
    policy = MazeCNN(d=D, hidden_dim=128, in_channels=4)
    policy.load_state_dict(policy_sd, strict=False)
    policy.to(dev).eval()
    Z = get_data(rung, policy)
    # encode everything once up front. Y = the single-rollout labels
    X, Y, X_test = enc(Z["M"], Z["S"], Z["G"]), torch.from_numpy(Z["y"]), enc(Z["tM"], Z["tS"], Z["tG"])
    grid = Z["grid"]
    p_true = grid.mean(1) # (N_TEST,) fraction of the 64 attempts that solved each maze
    h = TEST_REPS // 2
    # the answer key is itself an estimate. ceiling = the best correlation any critic could score against it
    # how: split the 64 attempts into two halves and correlate the halves' success rates (rel).
    # if the halves disagree, the key is noisy. the formula below (Spearman-Brown) turns that
    # half-vs-half agreement into the max correlation a PERFECT critic would get against all 64
    rel = np.corrcoef(grid[:, :h].mean(1), grid[:, h:].mean(1))[0, 1]
    ceiling = float(np.sqrt(2 * rel / (1 + rel)))
    print(f"\n=== policy s{rung}: success {100 * p_true.mean():.1f}% | best possible correlation {ceiling:.2f} ===", flush=True)
    print(f"{'architecture':10s} {'loss':4s} {'best lr':8s}  corr (mean of {len(SEEDS)} seeds)   all learning rates", flush=True)
    for arch, loss, lrs in VARIANTS:
        t0 = time.time()
        # per_lr[lr] = [corr for seed 0, corr for seed 1]
        per_lr = {lr: [train_and_score(arch, loss, lr, s, policy_sd, X, Y, X_test, p_true) for s in SEEDS] for lr in lrs}
        # best lr = the one with the highest mean correlation over the seeds
        best = max(per_lr, key=lambda k: np.mean(per_lr[k]))
        results[f"s{rung} {arch} {loss}"] = {"per_lr": {str(k): v for k, v in per_lr.items()}, "best_lr": best, "corr": float(np.mean(per_lr[best]))}
        # detail = every lr with both seeds' numbers, so I can see how sensitive the variant is
        detail = "  ".join(f"lr {k:g}: " + "/".join(f"{c:.2f}" for c in v) for k, v in per_lr.items())
        print(f"{arch:10s} {loss:4s} {best:<8g}  {np.mean(per_lr[best]):.2f}                    {detail}   ({time.time() - t0:.0f}s)", flush=True)
    results[f"s{rung} meta"] = {"success": float(p_true.mean()), "ceiling": ceiling}

# everything also goes to a json so the numbers survive after the Colab output is gone
out = os.path.join(OUT_DIR, "critic_test_results.json")
json.dump(results, open(out, "w"), indent=1)
print(f"\nsaved {out}")
