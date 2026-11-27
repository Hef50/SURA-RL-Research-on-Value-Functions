# GOAL: ANSWER Which kind of value function predicts "will the current policy solve this maze?" best
#
# For each frozen policy checkpoint:
#   1. label a stream of fresh mazes with ONE rollout each (success 0/1)  -> what a critic sees during training
#   2. roll out 1000 other mazes 64 times each                            -> answer key: true success rate per maze
#   3. train each critic variant on the stream, score it by correlation with the answer key
import sys, os, json, time, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
sys.path.insert(0, REPO)
from environment import MazeEnv, VecMazeEnv
from maze_encodings import encode_batch
from model import MazeCNN

D, MAX_STEPS = 8, 60
RUNGS = os.environ.get("RUNGS", "100,245,320").split(",")      # warm-start checkpoints: about 3%, 25%, 50% success
BS = 256                                                       # labelled mazes per critic update
N_UPDATES = int(os.environ.get("N_UPDATES", 400))              # 400 x 256 = 102,400 labelled mazes
N_TEST, TEST_REPS = int(os.environ.get("N_TEST", 1000)), int(os.environ.get("TEST_REPS", 64))
SEEDS = (0, 1)
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# (architecture, loss, learning rates to try). the best learning rate per row is reported
VARIANTS = [
    ("sep_init", "bce", (1e-3, 3e-3)),     # separate network, started as a copy of the policy weights
    ("sep",      "bce", (1e-3, 3e-3)),     # separate network, random start
    ("head",     "bce", (1e-3, 3e-3)),     # new 4096 -> 128 -> 1 head on the policy's FROZEN conv features
    ("linear",   "bce", (1e-3, 1e-2)),     # one linear layer on the policy's FROZEN 128-unit hidden layer
    ("sep_init", "mse", (1e-3, 3e-3)),     # same as row 1 but plain regression on the raw output
]


def make_mazes(n, seed):
    random.seed(seed); np.random.seed(seed)
    env = MazeEnv(D=D, max_steps=MAX_STEPS)
    M = np.empty((n, D, D), np.int8); S = np.empty((n, 2), np.int64); G = np.empty((n, 2), np.int64)
    for i in range(n):
        env.reset(); M[i] = env.maze; S[i] = env.agent_pos; G[i] = env.goal_pos
    return M, S, G


def enc(M, S, G, t=0):
    return torch.from_numpy(encode_batch(M, S, G, t=t, max_steps=MAX_STEPS))


@torch.no_grad()
def rollout(policy, M, S, G, chunk=32768):
    # one sampled episode per row from the frozen policy -> success (N,) of 0/1
    out = []
    for i in range(0, len(M), chunk):
        venv = VecMazeEnv(M[i:i + chunk], S[i:i + chunk], G[i:i + chunk], MAX_STEPS)
        reached = np.zeros(venv.N, bool)
        for t in range(MAX_STEPS):
            idx = np.flatnonzero(~venv.done)
            if idx.size == 0:
                break
            logits = policy(enc(venv.mazes[idx], venv.agent[idx], venv.goal[idx], t).to(dev), need_critic=False)[0]
            actions = np.zeros(venv.N, np.int64)
            actions[idx] = torch.multinomial(torch.softmax(logits, -1), 1).squeeze(1).cpu().numpy()
            r, _ = venv.step(actions)
            reached |= (r == 1.0)
        out.append(reached)
    return np.concatenate(out).astype(np.float32)


def get_data(rung, policy):
    path = os.path.join(OUT_DIR, f"critic_test_data_s{rung}_{N_UPDATES}_{N_TEST}x{TEST_REPS}.npz")
    if os.path.exists(path):
        return dict(np.load(path))
    t0 = time.time()
    M, S, G = make_mazes(BS * N_UPDATES, seed=1)
    tM, tS, tG = make_mazes(N_TEST, seed=2)
    y = rollout(policy, M, S, G)
    grid = rollout(policy, np.repeat(tM, TEST_REPS, 0), np.repeat(tS, TEST_REPS, 0), np.repeat(tG, TEST_REPS, 0)).reshape(N_TEST, TEST_REPS)
    Z = dict(M=M, S=S, G=G, y=y, tM=tM, tS=tS, tG=tG, grid=grid)
    np.savez_compressed(path, **Z)
    print(f"  data for s{rung}: {len(y)} labelled mazes, {N_TEST} x {TEST_REPS} answer key | {time.time() - t0:.0f}s", flush=True)
    return Z


class Critic(nn.Module):
    def __init__(self, arch, policy_sd):
        super().__init__()
        self.arch = arch
        self.net = MazeCNN(d=D, hidden_dim=128, in_channels=4)
        if arch != "sep":
            self.net.load_state_dict(policy_sd, strict=False)        # start from / read the policy's features
        if arch in ("head", "linear"):
            for p in self.net.parameters():
                p.requires_grad_(False)                              # the policy's layers stay frozen
        if arch == "head":
            self.fc = nn.Linear(64 * D * D, 128); self.out = nn.Linear(128, 1)
        if arch == "linear":
            self.out = nn.Linear(128, 1)

    def forward(self, x):
        n = self.net
        if self.arch in ("sep", "sep_init"):
            return n(x, need_critic=True)[1].view(-1)
        with torch.no_grad():
            feat = n.relu2(n.conv2(n.relu1(n.conv1(x)))).view(x.size(0), -1)
            hid = n.relu3(n.fc1(feat))
        return (self.out(F.relu(self.fc(feat))) if self.arch == "head" else self.out(hid)).view(-1)


def train_and_score(arch, loss, lr, seed, policy_sd, X, Y, X_test, p_true):
    torch.manual_seed(seed)
    model = Critic(arch, policy_sd).to(dev)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    for u in range(N_UPDATES):
        x, y = X[u * BS:(u + 1) * BS].to(dev), Y[u * BS:(u + 1) * BS].to(dev)
        raw = model(x)
        l = F.binary_cross_entropy_with_logits(raw, y) if loss == "bce" else F.mse_loss(raw, y)
        opt.zero_grad(); l.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        raw = model(X_test.to(dev))
        v = (torch.sigmoid(raw) if loss == "bce" else raw.clamp(0.0, 1.0)).cpu().numpy()
    return float(np.corrcoef(v, p_true)[0, 1]) if v.std() > 1e-8 else 0.0


results = {}
print(f"device {dev} | repo {REPO}", flush=True)
for rung in RUNGS:
    policy_sd = torch.load(os.path.join(REPO, "checkpoints", f"maze_CNN_s{rung}.pth"), map_location="cpu")
    policy = MazeCNN(d=D, hidden_dim=128, in_channels=4)
    policy.load_state_dict(policy_sd, strict=False); policy.to(dev).eval()
    Z = get_data(rung, policy)
    X, Y, X_test = enc(Z["M"], Z["S"], Z["G"]), torch.from_numpy(Z["y"]), enc(Z["tM"], Z["tS"], Z["tG"])
    grid = Z["grid"]; p_true = grid.mean(1); h = TEST_REPS // 2
    # the answer key is itself an estimate. ceiling = the best correlation any critic could score against it
    rel = np.corrcoef(grid[:, :h].mean(1), grid[:, h:].mean(1))[0, 1]
    ceiling = float(np.sqrt(2 * rel / (1 + rel)))
    print(f"\n=== policy s{rung}: success {100 * p_true.mean():.1f}% | best possible correlation {ceiling:.2f} ===", flush=True)
    print(f"{'architecture':10s} {'loss':4s} {'best lr':8s}  corr (mean of {len(SEEDS)} seeds)   all learning rates", flush=True)
    for arch, loss, lrs in VARIANTS:
        t0 = time.time()
        per_lr = {lr: [train_and_score(arch, loss, lr, s, policy_sd, X, Y, X_test, p_true) for s in SEEDS] for lr in lrs}
        best = max(per_lr, key=lambda k: np.mean(per_lr[k]))
        results[f"s{rung} {arch} {loss}"] = {"per_lr": {str(k): v for k, v in per_lr.items()}, "best_lr": best, "corr": float(np.mean(per_lr[best]))}
        detail = "  ".join(f"lr {k:g}: " + "/".join(f"{c:.2f}" for c in v) for k, v in per_lr.items())
        print(f"{arch:10s} {loss:4s} {best:<8g}  {np.mean(per_lr[best]):.2f}                    {detail}   ({time.time() - t0:.0f}s)", flush=True)
    results[f"s{rung} meta"] = {"success": float(p_true.mean()), "ceiling": ceiling}

out = os.path.join(OUT_DIR, "critic_test_results.json")
json.dump(results, open(out, "w"), indent=1)
print(f"\nsaved {out}")
