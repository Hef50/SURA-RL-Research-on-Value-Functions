# GOAL: ANSWER Does a value function make MaxRL more accurate, more efficient, or both?
#
# unlike the two critic tests, the policy actually TRAINS here. short training runs, every method starts from
# the same warm-start checkpoint and spends the same N rollouts per update, so the only difference is how
# those rollouts are spread over mazes and how each rollout is weighted:
#   MaxRL (no critic)        : G rollouts on each of N/G mazes, weight r/K
#   critic rules (G = 1)     : one rollout on each of N mazes, advantage (r - kappa*V) / V^alpha, V = critic's success estimate
#
# what comes out, per method:
#   mean@1   -> accuracy   (chance one attempt solves a held-out maze)
#   pass@10  -> coverage   (chance at least one of 10 attempts solves it)
#   speed-up -> efficiency (how much sooner it reached MaxRL G=32's final training success)
#
# run: python maxrl_vf_train.py . <folder for results>
# Resumable: a run whose result file exists is skipped, so after a disconnect just run the same command again.
# Settings come from environment variables: STARTS, SEEDS, METHODS, N, UPDATES, CRITIC_LR, VALUE_LOSS (bce or mse).
# nothing in the repo gets modified, this only reads model.py / environment.py / maze_encodings.py / checkpoints
import sys, os, json, time, random
from math import comb
import numpy as np, torch, torch.nn.functional as F

# arg 1 = where the repo lives, arg 2 = where results go (default: a vf_runs folder next to this file)
REPO = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT_DIR = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "vf_runs"))
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, REPO) # so the imports below find the repo's own files
from environment import MazeEnv, VecMazeEnv
from maze_encodings import encode_batch
from model import MazeCNN

# ---------------- settings ----------------
# os.environ.get("NAME", default) -> override from the shell, e.g.  STARTS=245 SEEDS=0 python maxrl_vf_train.py .
D, MAX_STEPS = 8, 60 # same maze size + horizon as train-reinforce.py
N = int(os.environ.get("N", 256))                              # rollouts per update, every method
# policy lr + entropy bonus match train-reinforce.py
# FLOOR -> V can't go below 1/32 when we divide by it, so one tiny V can't blow up the update
# (same cap a group of 32 gives MaxRL: its weight is at most 32x)
POLICY_LR, ENT_COEF, FLOOR = 5e-5, 0.01, 1 / 32                # FLOOR only limits V in the denominator
CRITIC_LR = float(os.environ.get("CRITIC_LR", 3e-3)) # 60x the policy's, the best one in the frozen-policy test
VALUE_LOSS = os.environ.get("VALUE_LOSS", "bce") # "bce" or "mse", how the critic is trained

# TWO EXTRA MODIFICATIONS to MaxRL
# BLEND_M -> how many "pretend rollouts" the critic's V counts for when it's blended with the group's success count
BLEND_M = float(os.environ.get("BLEND_M", 4))
# PRETRAIN -> critic-only updates on the frozen starting policy before the policy starts training (0 = off)
PRETRAIN = int(os.environ.get("PRETRAIN", 0))

STARTS = [int(s) for s in os.environ.get("STARTS", "100,245").split(",")]    # checkpoints: s100 = 3%, s245 = 25%, s320 = 50%
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
# how many updates each run gets, per starting checkpoint. weaker starts get more bc they learn slower
UPDATES = {100: 800, 245: 600, 320: 500, 1300: 400}
if os.environ.get("UPDATES"):
    # UPDATES=<number> overrides the table above for every start (handy for a quick smoke test)
    UPDATES = {s: int(os.environ["UPDATES"]) for s in STARTS}
# final exam: VAL_MAZES held-out mazes, VAL_REPS attempts each
VAL_MAZES, VAL_REPS = int(os.environ.get("VAL_MAZES", 600)), int(os.environ.get("VAL_REPS", 16))
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU on Colab, CPU on the laptop
# WANDB=1 -> also log every run to Weights & Biases (off by default, the json files are still written either way)
USE_WANDB = os.environ.get("WANDB", "0") == "1"
if USE_WANDB:
    import wandb

# every method that gets compared
# name: (group size G, uses critic, kappa, alpha).  advantage = (r - kappa*V) / max(V, FLOOR)^alpha
#   kappa = how much of V gets subtracted as a baseline (0 = none, 1 = all of it). only changes the noise
#   alpha = how hard the weight leans toward hard mazes (0 = not at all, 1 = MaxRL's full 1/V)
METHODS = {
    "maxrl_G32":     (32, False, None, None),     # MaxRL as it is run today
    "maxrl_G8":      (8, False, None, None),      # smaller groups, no critic
    "rloo_G8":       (8, False, None, None),      # r - success rate of the other 7 rollouts in the group
    "grpo_G8":       (8, False, None, None),      # (r - group mean) / group std
    "reinforce":     (1, False, 0.0, 0.0),        # r
    "r-V":           (1, True, 1.0, 0.0),         # REINFORCE with the critic as baseline
    "r/V":           (1, True, 0.0, 1.0),         # MaxRL weight from the critic, no baseline
    # blend: groups of G like MaxRL, but divide by p_hat = (K + m*V) / (G + m) instead of K/G
    "blend_G8":      (8, True, 0.0, 1.0),         # r / p_hat
    "blend_G8_b":    (8, True, 1.0, 1.0),         # (r - p_hat) / p_hat
    "blend_G4":      (4, True, 0.0, 1.0),         # same with groups of 4
}

# METHODS=<comma list> picks a subset, default = run all of them
RUN = [m for m in os.environ.get("METHODS", ",".join(METHODS)).split(",")]


def make_mazes(n):
    # n fresh random mazes -> M: (n, D, D) walls, S: (n, 2) starts, G: (n, 2) goals
    # no seed argument here on purpose: the caller seeds once per run, then every update draws NEW mazes
    env = MazeEnv(D=D, max_steps=MAX_STEPS)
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
    # mazes -> network input (N, 4, D, D), already moved to the GPU. t = current step, for the time channel
    return torch.from_numpy(encode_batch(M, S, G, t=t, max_steps=MAX_STEPS)).to(dev)


def load(start):
    # a fresh MazeCNN loaded with the warm-start checkpoint for this rung
    # used twice: once for the policy, once more for the critic (which starts as a copy of the policy)
    m = MazeCNN(d=D, hidden_dim=128, in_channels=4)
    m.load_state_dict(torch.load(os.path.join(REPO, "checkpoints", f"maze_CNN_s{start}.pth"), map_location="cpu"), strict=False)
    return m.to(dev)


def rollout(model, M, S, G, grad):
    # one sampled episode per row. returns success (n,), sum of log-probs (n,) and mean entropy per step
    # grad=True  -> training rollouts, keeps the graph so we can backprop through sum_logp
    # grad=False -> eval rollouts, no graph (faster, less memory)
    n = len(M)
    venv = VecMazeEnv(M, S, G, MAX_STEPS)
    reached = np.zeros(n, bool) # did each episode end with STOP on the goal
    sum_logp = torch.zeros(n, device=dev) # log pi(a_t | s_t) summed over each episode's steps
    ent = torch.zeros((), device=dev) # running total of the policy's entropy, for the entropy bonus
    steps = 0 # total (episode, step) pairs actually played
    with torch.set_grad_enabled(grad):
        for t in range(MAX_STEPS):
            # indices of the episodes still running. ~ = element-wise NOT
            idx = np.flatnonzero(~venv.done)
            if idx.size == 0:
                break # everything finished early
            # only the still-running episodes go through the network
            # log_softmax -> (running, 5) log-probabilities over the 5 actions
            logp = torch.log_softmax(model(enc(venv.mazes[idx], venv.agent[idx], venv.goal[idx], t), need_critic=False)[0], -1)
            # sample one action each. .detach() bc sampling itself is not something we differentiate
            a = torch.multinomial(logp.detach().exp(), 1).squeeze(1)
            if grad:
                # add each running episode's log-prob of the action it took into ITS slot of sum_logp
                # index_add (not +=) so autograd can track it. gather picks the chosen action's log-prob
                sum_logp = sum_logp.index_add(0, torch.from_numpy(idx).to(dev), logp.gather(1, a[:, None]).squeeze(1))
                # entropy = -sum p log p, summed over all running episodes at this step
                ent = ent - (logp.exp() * logp).sum()
            steps += idx.size
            # finished episodes get a dummy action 0, the env ignores actions for done rows
            actions = np.zeros(n, np.int64)
            actions[idx] = a.cpu().numpy()
            r, _ = venv.step(actions)
            # reward is 1 only on a successful STOP at the goal. |= keeps it True once it's True
            reached |= (r == 1.0)
    return reached, sum_logp, ent / max(steps, 1)


def success_grid(model, M, S, G, reps, chunk=16384):
    # eval: every maze attempted `reps` times -> (mazes, reps) grid of 0/1
    # np.repeat puts each maze reps times in a row, so the reshape at the end gives one row per maze
    model.eval()
    Mr, Sr, Gr = np.repeat(M, reps, 0), np.repeat(S, reps, 0), np.repeat(G, reps, 0)
    out = np.concatenate([rollout(model, Mr[i:i + chunk], Sr[i:i + chunk], Gr[i:i + chunk], False)[0] for i in range(0, len(Mr), chunk)])
    model.train()
    return out.reshape(len(M), reps).astype(np.float32)


def pass_at(grid, k):
    # chance that k of the attempts contain a success, averaged over mazes
    # exact from the grid, no resampling: a maze with x successes out of n attempts ->
    # P(a random k of the n are ALL failures) = C(n - x, k) / C(n, k), and pass@k = 1 - that
    n = grid.shape[1]
    return float(np.mean([1 - comb(n - int(x), k) / comb(n, k) for x in grid.sum(1)]))


def critic_p(critic, x):
    # critic forward pass on start states -> (raw output, V in [0, 1])
    # bce: raw is a logit, V = sigmoid(raw).  mse: raw is the prediction itself, clipped into range
    # raw is what the critic's loss is computed on, V is what the policy update reads
    raw = critic(x, need_critic=True)[1].view(-1)
    return raw, (torch.sigmoid(raw) if VALUE_LOSS == "bce" else raw.clamp(0.0, 1.0))


def train(method, start, seed, val):
    # ONE full training run: `method` from checkpoint `start` with this seed. val = the held-out mazes
    # G = rollouts per maze, B = mazes per update -> G * B = N rollouts for every method
    G, use_critic, kappa, alpha = METHODS[method]
    B = N // G
    updates = UPDATES[start]
    # same seed -> same stream of training mazes and same sampling noise
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = load(start)
    opt = torch.optim.Adam(model.parameters(), lr=POLICY_LR)
    critic = opt_c = None
    if use_critic:
        critic = load(start)                           # separate network, started from the policy's weights
        opt_c = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR) # its own optimizer -> its own (higher) lr
        with torch.no_grad():
            # zero the last layer's weights -> the critic outputs the SAME number for every maze at first
            # that number gets set from the first batch below. so no warm-up phase is needed: V is a sane
            # constant from update 1 and gets sharper per maze as the critic learns
            critic.value_head.weight.zero_()           # starts as a constant, set to the first batch's success rate below
        # pre-training: the policy is frozen, only the critic learns. one rollout on each of N fresh mazes per update
        for p in range(PRETRAIN):
            Mp, Sp, Gp = make_mazes(N)
            # grad=False -> these rollouts are only labels for the critic, the policy gets no update from them
            y = torch.from_numpy(rollout(model, Mp, Sp, Gp, False)[0].astype(np.float32)).to(dev)
            if p == 0:
                # same starting constant as below, just set from the first pre-training batch instead
                p_bar = float(y.mean().clamp(0.01, 0.99))
                with torch.no_grad():
                    critic.value_head.bias.fill_(float(np.log(p_bar / (1 - p_bar))) if VALUE_LOSS == "bce" else p_bar)
            raw, _ = critic_p(critic, enc(Mp, Sp, Gp))
            c_loss = F.binary_cross_entropy_with_logits(raw, y) if VALUE_LOSS == "bce" else F.mse_loss(raw, y)
            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()
    # hist = success rate of every update, curve = (update, running average of the last 100) every 10 updates
    hist, curve, t0 = [], [], time.time()
    if USE_WANDB:
        # one W&B run per (method, start, seed). group -> all of test 3 sits together in the SURA project
        wandb.init(project="SURA", group="vf_test3", name=f"{tag(method)}_s{start}_seed{seed}", reinit=True,
                  config={"method": method, "start": start, "seed": seed, "N": N, "G": G, "updates": updates,
                          "critic_lr": CRITIC_LR, "value_loss": VALUE_LOSS, "pretrain": PRETRAIN, "blend_m": BLEND_M})
    for u in range(1, updates + 1):
        M, S, Gs = make_mazes(B) # B fresh mazes this update
        # np.repeat -> each maze appears G times in a row, so the group's rollouts sit next to each other
        reached, sum_logp, ent = rollout(model, np.repeat(M, G, 0), np.repeat(S, G, 0), np.repeat(Gs, G, 0), True)
        # R: (B, G) success grid, one row per maze, one column per rollout of that maze
        R = torch.from_numpy(reached.reshape(B, G).astype(np.float32)).to(dev)
        if use_critic:
            if u == 1 and PRETRAIN == 0: # a pre-trained critic already has its constant, don't overwrite it
                # set the critic's starting constant = this first batch's success rate (kept away from 0 and 1)
                # bce: the bias is a logit, so convert p -> log(p / (1 - p)).  mse: the bias is the prediction itself
                p_bar = float(R.mean().clamp(0.01, 0.99))
                with torch.no_grad():
                    critic.value_head.bias.fill_(float(np.log(p_bar / (1 - p_bar))) if VALUE_LOSS == "bce" else p_bar)
            # V(s_0) for each of the B mazes, from ONE forward pass on the start states
            raw, V = critic_p(critic, enc(M, S, Gs))
            # critic target = did the rollout on this maze succeed (R.mean(1) is K/G, which is just r when G = 1)
            c_loss = F.binary_cross_entropy_with_logits(raw, R.mean(1)) if VALUE_LOSS == "bce" else F.mse_loss(raw, R.mean(1))
            opt_c.zero_grad()
            c_loss.backward()
            opt_c.step()
            # .detach() so the policy loss can't backprop into the critic. [:, None] -> (B, 1) to broadcast against R
            # note V was computed BEFORE the critic's update on this batch, so it never saw these labels
            V = V.detach()[:, None]                    # the policy update reads V as a number
            # the whole family in one line. the baseline uses the real V, only the denominator is floored
            if method.startswith("blend"):
                # two guesses of the same success rate: the group's count K (worth G rollouts) and the critic's V (worth BLEND_M)
                K = R.sum(1, keepdim=True) # (B, 1) successes in each group
                P = ((K + BLEND_M * V) / (G + BLEND_M)).clamp(min=FLOOR)
                # MaxRL's r / K is r / (G * K/G). here K/G is swapped for the blended P, so K = 0 can't divide by zero
                A = (R - kappa * P) / P / G
            else:
                A = (R - kappa * V) / V.clamp(min=FLOOR) ** alpha / G
        elif method == "reinforce":
            A = R / G # plain REINFORCE: weight = the reward, nothing else
        elif method.startswith("rloo"):
            K = R.sum(1, keepdim=True) # (B, 1) successes in each group
            # leave-one-out baseline: (K - R) / (G - 1) = success rate of the OTHER rollouts on the same maze
            A = (R - (K - R) / (G - 1)) / G
        elif method.startswith("grpo"):
            mu = R.mean(1, keepdim=True) # (B, 1) success rate of each group
            # z-score inside the group. reward is 0/1 so the group's std is sqrt(mu * (1 - mu))
            # all-fail and all-success groups have r - mu = 0, so they give no update
            A = (R - mu) / (torch.sqrt(mu * (1 - mu)) + 1e-4) / G
        else:
            K = R.sum(1, keepdim=True) # (B, 1) successes in each group
            A = torch.where(K > 0, R / K.clamp(min=1.0), torch.zeros_like(R))      # MaxRL: r / K, silent when K = 0
        # policy gradient loss: -(advantage * log-prob of the whole episode), averaged over mazes
        # minus the entropy bonus so the policy doesn't collapse to one action too early
        loss = -(A.reshape(-1) * sum_logp).sum() / B - ENT_COEF * ent
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(reached.mean()))
        if u % 10 == 0:
            curve.append((u, 100 * float(np.mean(hist[-100:]))))
            if USE_WANDB:
                wandb.log({"train_success_last100": curve[-1][1]}, step=u)
        if u % 100 == 0:
            print(f"    u {u:4d}/{updates} | train success (last 100) {curve[-1][1]:5.1f}% | {(time.time() - t0) / u:.2f} s/update", flush=True)
    # final exam on the held-out mazes
    g = success_grid(model, *val, VAL_REPS)
    # mean1 = accuracy, pass10 = coverage, never = % of mazes with zero successes in all attempts
    # min(10, VAL_REPS) so pass@10 still works if a smoke test uses fewer than 10 attempts
    res = {"method": method, "start": start, "seed": seed, "mean1": 100 * float(g.mean()), "pass10": 100 * pass_at(g, min(10, VAL_REPS)),
           "never": 100 * float((g.sum(1) == 0).mean()), "train_last100": curve[-1][1], "curve": curve,
           "sec_per_update": (time.time() - t0) / updates, "critic_corr": None}
    if use_critic:
        # how good did the critic end up: correlation between its V and the real success rate on the held-out mazes
        with torch.no_grad():
            v = critic_p(critic, enc(*val))[1].cpu().numpy()
        res["critic_corr"] = float(np.corrcoef(v, g.mean(1))[0, 1]) if v.std() > 1e-8 else 0.0
    if USE_WANDB:
        # final exam numbers go in the run's summary, so they show up as columns in the W&B runs table
        wandb.run.summary.update({k: res[k] for k in ("mean1", "pass10", "never", "critic_corr")})
        wandb.finish()
    return res


def tag(method):
    # display name for the tables. critic methods also show the critic settings, so runs with a
    # different CRITIC_LR / VALUE_LOSS show up as their own rows
    if not METHODS[method][1]:
        return method
    extra = (f", m {BLEND_M:g}" if method.startswith("blend") else "") + (f", pre {PRETRAIN}" if PRETRAIN else "")
    return method + f" [critic lr {CRITIC_LR:g}, {VALUE_LOSS}{extra}]"


def fname(method, start, seed):
    # result file for one run. the name carries everything that defines the run, which is what makes
    # resume work: file exists -> that exact run is already done
    # "/" and brackets can't go in file names, so (r-V)/V becomes r-VdV
    safe = method.replace("/", "d").replace("(", "").replace(")", "")
    crit = f"_clr{CRITIC_LR:g}_{VALUE_LOSS}" if METHODS[method][1] else ""
    if METHODS[method][1]:
        # blend weight + pre-training go in the name too, so those runs don't collide with the old ones
        crit += (f"_m{BLEND_M:g}" if method.startswith("blend") else "") + (f"_pre{PRETRAIN}" if PRETRAIN else "")
    return os.path.join(OUT_DIR, f"run_{safe}_s{start}_seed{seed}_N{N}{crit}.json")


# ---------------- run everything that isn't done yet ----------------
print(f"device {dev} | repo {REPO} | results in {OUT_DIR}", flush=True)
for start in STARTS:
    # fixed seed -> the exam mazes are identical for every method and seed from this start
    random.seed(12345)
    np.random.seed(12345)
    val = make_mazes(VAL_MAZES)                         # the same held-out mazes for every run from this start
    for seed in SEEDS:
        for method in RUN:
            path = fname(method, start, seed)
            if os.path.exists(path):
                continue # already finished in an earlier session
            print(f"  start s{start} | seed {seed} | {tag(method)}", flush=True)
            res = train(method, start, seed, val)
            json.dump(res, open(path, "w"))
            print(f"    final: mean@1 {res['mean1']:.1f} | pass@10 {res['pass10']:.1f} | never solved {res['never']:.1f}%"
                  + (f" | critic corr {res['critic_corr']:.2f}" if res["critic_corr"] is not None else ""), flush=True)

# ---------------- summary tables ----------------
# summary: accuracy (mean@1), coverage (pass@10) and efficiency (updates needed to match MaxRL G=32's final training success)
for start in STARTS:
    rows = {} # display name -> list of that method's results, one per seed
    for seed in SEEDS:
        # the bar every method is timed against = where MaxRL G=32 ended up with the SAME seed
        base = fname("maxrl_G32", start, seed)
        target = json.load(open(base))["train_last100"] if os.path.exists(base) else None
        for method in METHODS:
            path = fname(method, start, seed)
            if not os.path.exists(path):
                continue
            r = json.load(open(path))
            total = r["curve"][-1][0] # how many updates the run had
            # first update where this method's running success reached the bar
            # (u >= 100 so the running average covers a full 100 updates before it counts)
            hit = next((u for u, t in r["curve"] if u >= 100 and t >= target), None) if target is not None else None
            # speed-up = total / hit, e.g. reaching the bar at update 300 of 600 = 2x. None = never got there
            r["speedup"] = total / hit if hit else None
            rows.setdefault(tag(method), []).append(r)
    print(f"\n=== start s{start} | {N} rollouts per update | {VAL_MAZES} held-out mazes x {VAL_REPS} attempts | mean over seeds ===")
    print(f"{'method':42s} seeds  mean@1  pass@10  never%  critic corr  speed-up vs MaxRL G32")
    for name, rs in rows.items():
        # mean over the seeds that have a value for this column (nan if none do, e.g. critic corr for MaxRL)
        mean = lambda k: np.mean([r[k] for r in rs if r[k] is not None]) if any(r[k] is not None for r in rs) else float("nan")
        slow = sum(r["speedup"] is None for r in rs) # seeds that never reached the bar
        print(f"{name:42s} {len(rs):3d}    {mean('mean1'):5.1f}   {mean('pass10'):5.1f}   {mean('never'):5.1f}     {mean('critic_corr'):5.2f}        "
              + (f"{mean('speedup'):.2f}x" if slow < len(rs) else "never reached") + (f" ({slow} seed(s) never reached)" if 0 < slow < len(rs) else ""))
