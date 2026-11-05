import os
import json
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import wandb
import time

from environment import MazeEnv, VecMazeEnv
from maze_encodings import encode_as_2d_channels, encode_batch
from model import MazeCNN
from evaluate import evaluate, EvalMode
from maze_generation import build_fixed_eval_set

# use CUDA if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using hardware accelerator: {device}")

# input size is fixed every step, so let cudnn autotune the conv algos once and reuse them
# (harmless on cpu, nice little speedup on the T4)
torch.backends.cudnn.benchmark = True

# a collapsed policy (entropy 0) pushes softmax probabilities below float32's normal range (~1e-38).
# CPUs crawl on those "denormal" numbers -> the laptop's dead lr=1.28e-2 runs slowed to 40-90 s/update.
# flushing them to zero changes nothing a healthy run can see (no-op on the GPU)
torch.set_flush_denormal(True)

def resolve_path(filename):
    # prefer checkpoints/<name>, fall back to cwd (handy for flat Colab uploads)
    ckpt_path = os.path.join("checkpoints", filename)
    if os.path.exists(ckpt_path):
        return ckpt_path
    return filename

def set_seed(seed):
    # maze layouts come from np.random (generate_maze) and start/goal from random.sample
    # (place_start_goal), so a reproducible run has to pin both plus torch's sampling RNG
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_reinforce(
    # -- HYPERPARAMETERS (defaults; a sweep entry overrides any subset of these by name) --
    ALGORITHM="MaxRL",
    USE_BASELINE=False, # Enable baseline critic value function
    D=8, # size of maze
    GAMMA=0.99, # discount factor for future rewards
    LEARNING_RATE=5e-5, # Lower LR for RL for policy gradient stability
    TOTAL_UPDATES=200, # How many gradient steps (how many times optimizer.step() called)
    BATCH_SIZE=32, # Mazes (independent environments) per update
    GROUP_SIZE=8, # Rollouts per maze (1 for REINFORCE, __ for group methods)
    MAX_STEPS=60,
    LOG_INTERVAL=10, # Log interval to W&B -> every __ updates
    EVAL_INTERVAL=20, # Evaluate on held-out test mazes every __ updates
    CRITIC_COEFF=0.1, # downscaling critic's dominance to protect policy learning if needed
    ENTROPY_COEFF=0.01, # Exploration coefficient (beta) to scale the policy entropy bonus, preventing premature mode collapse
    USE_FIXED_VAL=True,
    VAL_SEED=12350,
    NUM_VAL_MAZES=100,
    USE_CRITIC=False, # replace the group statistic with a learned V(s_0) (the thesis knob)
    BINARY_REWARD=True, # advantages/critic targets use the raw success indicator, not shaped R
    VALUE_FLOOR=0.05, # 1/p explodes on near-unsolvable mazes -> caps the MaxRL weight at 20
    CRITIC_WARMUP=20, # updates spent fitting the critic before the policy trusts it
    IN_CHANNELS=4, # 4 = walls/agent/goal/timestep. 3 = the old encoding, for the ablation.
    STARTER=None,  # defaults by channel count, so a 3ch run can't load a 4ch warm-start
    SEED=0, # train-side RNG seed -> same config, different seed = a repeat, not a duplicate
    TAG="", # free-form suffix so one-off sweep variants are findable in W&B
    WANDB_GROUP=None, # collapses every run of a sweep into one group in the W&B UI
):
    set_seed(SEED)


    # RUN NAMING - give every run a unique name
    algo_config = ALGORITHM if ALGORITHM != "REINFORCE" else ("REINFORCE_Baseline" if USE_BASELINE else "Vanilla_REINFORCE")
    CURRENT_GROUP = GROUP_SIZE if ALGORITHM != "REINFORCE" else 1

    # every knob a sweep can vary has to be in BOTH names. group size, batch size, lr and the
    # warm start all vary this week -> leave one out and two runs share a .pth, and the later
    # run silently overwrites the earlier one's weights. val_tag dropped: it never varies and
    # it's already in the config, it was only making the W&B legend truncate
    run_name = f"RL_{algo_config}_G{CURRENT_GROUP}_B{BATCH_SIZE}_{D}x{D}_lr{LEARNING_RATE:g}_s{SEED}"

    if USE_CRITIC:
        # "MaxRL" and "MaxRL + learned V" must never share a run name or a .pth file
        algo_config += "_V"
        run_name += "_V"
    if IN_CHANNELS != 4:
        # a 3-channel ablation run must never share a run name or a .pth with its 4-channel
        # twin - same algorithm, group size, and seed, so TAG is the only thing left
        # to separate them. Folding it into TAG means out_name picks it up automatically.
        TAG = f"{TAG}_c{IN_CHANNELS}" if TAG else f"c{IN_CHANNELS}"
    if STARTER:
        # warm-start sweep: tag the run with the BC rung it started from. maze_CNN_s225.pth -> ws_s225
        ws = os.path.splitext(os.path.basename(STARTER))[0].replace("maze_CNN_", "ws_")
        TAG = f"{TAG}_{ws}" if TAG else ws
    if TAG:
        run_name += f"-{TAG}"

    # checkpoint filename carries the same fields as the run name, for the same reason
    out_name = (f"maze_{algo_config}_G{CURRENT_GROUP}_B{BATCH_SIZE}_{D}x{D}_lr{LEARNING_RATE:g}_s{SEED}"
                + (f"_{TAG}" if TAG else "") + ".pth")

    # Dependent Reference Counts
    TOTAL_ENVS = TOTAL_UPDATES * BATCH_SIZE # Num mazes
    TOTAL_ROLLOUTS = TOTAL_ENVS * CURRENT_GROUP

    wandb.init(
        project="SURA",
        name=run_name,
        group=WANDB_GROUP, # every run in a sweep shares this -> W&B can average/compare them
        reinit=True, # a sweep calls init() many times in one process
        config={
            "seed": SEED,
            "batch_size": BATCH_SIZE,
            "total_updates": TOTAL_UPDATES,
            "grid_size": D,
            "in_channels": IN_CHANNELS,
            "algorithm": algo_config,
            "group_size": CURRENT_GROUP,
            "gamma": GAMMA,
            "lr": LEARNING_RATE,
            "max_steps": MAX_STEPS,
            "use_baseline": USE_BASELINE,
            "critic_coeff": CRITIC_COEFF if (USE_CRITIC or USE_BASELINE) else 0.0,
            "use_critic": USE_CRITIC,
            "binary_reward": BINARY_REWARD,
            "value_floor": VALUE_FLOOR if USE_CRITIC else None,
            "critic_warmup": CRITIC_WARMUP if USE_CRITIC else 0,
            "entropy_coeff": ENTROPY_COEFF,
            "use_fixed_val": USE_FIXED_VAL,
            "val_seed": VAL_SEED if USE_FIXED_VAL else None,
            "num_val_mazes": NUM_VAL_MAZES,
            "total_envs": TOTAL_ENVS, 
            "total_rollouts": TOTAL_ROLLOUTS
        }
    )

    # make global_step the x-axis for everything
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")


    env = MazeEnv(D=D, max_steps=MAX_STEPS)
    val_env = MazeEnv(D=D, max_steps=MAX_STEPS)
    fixed_val_mazes = (
        build_fixed_eval_set(D=D, num_mazes=NUM_VAL_MAZES, seed=VAL_SEED)
        if USE_FIXED_VAL else None
    )



    # Load model to graphics card memory (VRAM)
    model = MazeCNN(d=D, hidden_dim=128, in_channels=IN_CHANNELS).to(device)

    # The warm-start has to match the architecture: conv1.weight is [32, IN_CHANNELS, 3, 3],
    # and load_state_dict(strict=False) does NOT forgive a shape mismatch on a key that
    # exists - it only relaxes missing/unexpected keys. 
    # So derive the file from the channel count rather than trusting the caller
    starter_file = STARTER or ("BFS_BC_CNN-RL-starter.pth" if IN_CHANNELS == 4
                               else "BFS_BC_CNN-RL-starter-3ch.pth")
    starter_path = resolve_path(starter_file)
    model.load_state_dict(torch.load(starter_path, map_location=device), strict=False)
    print(f"Loaded {IN_CHANNELS}-channel warm-start from {starter_path}.")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    global_step = 0

    # Initialize success tracking window
    success_history = [] 

    # resolved BEFORE the loop because the mid-run snapshot writes to it every 250 updates
    # (out_name was built alongside run_name so the two always agree)
    out_dir = "checkpoints" if os.path.isdir("checkpoints") else "."
    out_path = os.path.join(out_dir, out_name)

    # progress reporting is TIME-based, not update-based, so the cadence stays ~constant
    # regardless of what s/update turns out to be on whatever GPU we land on
    PROGRESS_EVERY_S = 30
    t_start = time.time()
    t_last_report = t_start

    # divergence guard for the lr sweep. a high-lr run that crashes at update 400 would otherwise
    # burn its remaining budget producing garbage, and we'd be eyeballing which runs "crashed"
    CRASH_WARMUP = 200  # updates before the collapse check arms -> the 100-update window has to fill first
    CRASH_DROP = 20.0   # points below the run's own best rolling success that count as a collapse
    # second check, for runs that die before they ever have a "best": the CPU pilot's GRPO at lr 3.2e-3
    # learned to never STOP within 5 updates and sat at 0% for the whole run without tripping CRASH_DROP
    CRASH_WARMUP_START = 50
    best_rolling = 0.0
    crashed, crash_reason = False, ""
    
    print("Beginning on-policy RL optimization loop...") 

    for update in range(TOTAL_UPDATES):
        if update == 20:
            # early read so you can decide whether to walk away, before the first [progress] line
            per_update = (time.time() - t_start) / 20
            print(f"[timing] {per_update:.3f}s/update -> ~{per_update * TOTAL_UPDATES / 60:.1f} min for this run", flush=True)
        model.train() # set to training mode so parameters track autograd updates
        CURRENT_GROUP_SIZE = GROUP_SIZE if ALGORITHM != "REINFORCE" else 1
        N = BATCH_SIZE * CURRENT_GROUP_SIZE # total parallel rollouts we run this update
        # critic head only needed for REINFORCE with baseline for backwards compatibility
        need_critic = USE_CRITIC or (ALGORITHM == "REINFORCE" and USE_BASELINE)

        # sample BATCH_SIZE mazes; for each maze, duplicate the layout GROUP_SIZE times so consecutive
        # blocks of GROUP_SIZE rollouts share one maze. that shared block is one "group" for RLOO/GRPO/MaxRL.
        # (caches static maze for group rollouts + stores fixed start/goal coords of agent)
        mazes, starts, goals = [], [], []
        for _ in range(BATCH_SIZE):
            env.reset()
            for _ in range(CURRENT_GROUP_SIZE):
                mazes.append(np.copy(env.maze)) # restores/caches frozen maze obstacle layout
                starts.append(tuple(env.agent_pos)) # stores fixed start coords of agent
                goals.append(tuple(env.goal_pos))

        # one batched env that steps all N rollouts together -> one forward pass per timestep
        # (teleports every agent back to its start when constructed; steps reset to 0 for max step count)
        venv = VecMazeEnv(mazes, starts, goals, MAX_STEPS)

        # per-timestep buffers (stacks of step log-probs / entropies / rewards / values across the group)
        # later stacked into (T, N) once the rollout finishes
        logp_steps, ent_steps, rew_steps, mask_steps, value_steps = [], [], [], [], []
        reached = np.zeros(N, dtype=bool) # tracks success of each rollout (STOP on goal -> reward == 1)

        for t in range(MAX_STEPS):
            active = ~venv.done # boolean completion tracker: who's still alive at the start of this step
            if not active.any():
                break # everyone finished early, no point looping the rest of MAX_STEPS

            # (N, C, D, D) snapshot of every current state
            # np array for C-style contiguous memory allocation, dtype float32 for casting bc that's what model uses
            # t is the loop variable - every rollout in the batch is at the SAME timestep,
            # because VecMazeEnv.steps is one global counter and finished rollouts are frozen
            # by the done mask. IN_CHANNELS==3 passes t=None and reproduces the old encoding.
            states = encode_batch(venv.mazes, venv.agent, venv.goal,
                                  t=(t if IN_CHANNELS == 4 else None), max_steps=MAX_STEPS)
            # Tensor object cast to track gradients and do fast matrix multiplication; allocate to GPU before the forward pass
            state_tensor = torch.from_numpy(states).to(device) # encode_batch already hands us float32

            # THE win: a single batched forward for all N rollouts instead of N tiny batch-1 ones
            logits, state_value = model(state_tensor, need_critic=need_critic)

            # a diverged run shows up HERE first: the bad step already wrote NaN/inf into the weights,
            # and Categorical() raises on non-finite logits before any loss exists to check. flag it
            # and bail out of this rollout; the update loop breaks right after
            if not torch.isfinite(logits).all():
                crashed, crash_reason = True, "nonfinite_logits"
                break

            # create sampling distribution from our logits + sample from it
            # logits= lets torch do the softmax (same as softmax with dim=-1 since logits is (N, 5))
            # -> this is why we're using torch distribution btw, so we don't have to write logprob and entropy functions ourselves
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()

            # calculate logprob and policy entropy
            # this logprob = pi_theta(a_t | s_t)
            logp_steps.append(dist.log_prob(actions)) # (N,), kept on the graph for backprop
            ent_steps.append(dist.entropy())
            if need_critic:
                value_steps.append(state_value.view(-1)) # (N,) critic predictions, one per rollout

            # ONE gpu->cpu sync per timestep (not per env) -> then step the numpy env in bulk
            actions_np = actions.detach().cpu().numpy()
            reward_raw, done = venv.step(actions_np)
            # Tracks success of current rollout (env only gives reward==1 on STOP at goal)
            reached |= (reward_raw == 1.0)

            # Append values to trajectory: step penalty on every active, non-success step to discourage wandering
            # (same rule as before: no penalty once the +1 goal reward fired)
            penalty = np.where(active & (reward_raw != 1.0), -0.005, 0.0).astype(np.float32)
            wrong_stop = active & (actions_np == 4) & (reward_raw == 0.0)
            penalty = np.where(wrong_stop, -0.5, penalty)
            shaped = reward_raw + penalty

            rew_steps.append(torch.from_numpy(shaped).to(device)) # per-step negative reward shaping
            mask_steps.append(torch.from_numpy(active.astype(np.float32)).to(device)) # 1 while alive

        if crashed:
            # the rollout loop above only exits one level; this leaves the update loop too
            print(f"[crash] non-finite logits at update {global_step}", flush=True)
            break

        # stack the time buffers into (T, N)
        # Explanation of torch.stack()
        # CONVENIENCE: torch turns python list into one (T, N) tensor so we can call convenient .sum() functions
        # IMPORTANCE: creates a master 'StackBackward' intersection node in the computational graph, allowing the trace backward:
        # loss -> sumbackward from sum -> stackbackward from stack -> mulbackward from log_prob * adv -> categorical from dist
        # -> dist -> logits -> model -> weights
        logp = torch.stack(logp_steps) # with grad
        ent = torch.stack(ent_steps)   # with grad
        rew = torch.stack(rew_steps)   # shaped rewards, no grad (targets)
        mask = torch.stack(mask_steps) # 1.0 for steps a rollout was actually active

        # sum of step log-probabilities for each group rollout / total shaped reward / length
        sum_logp = (logp * mask).sum(dim=0)    # (N,)
        total_reward = (rew * mask).sum(dim=0) # (N,) accumulated terminal-ish total reward (sum of shaped steps)
        lengths = mask.sum(dim=0)              # (N,) response length in steps

        # exploration: mean policy entropy across every action we actually sampled (prevents premature mode collapse)
        entropy_bonus = (ent * mask).sum() / mask.sum().clamp(min=1.0)

        # binary terminal reward: the only thing a verifier would give us in the LLM analogue
        r_bin = torch.from_numpy(reached.astype(np.float32)).to(device)  # (N,)
        adv_reward = r_bin if BINARY_REWARD else total_reward.detach()

        # reshape rewards to (BATCH_SIZE, GROUP) so each row is one maze's group of rollouts.
        # built from adv_reward so the group and critic paths are only ever different in the
        # baseline they use, never in what counts as reward
        R = adv_reward.cpu().numpy().reshape(BATCH_SIZE, CURRENT_GROUP_SIZE)

        # group success counts, pulled up out of the MaxRL branch so GRPO runs get them too.
        # built from reached, not R -> same thing while BINARY_REWARD=True, but they'd split
        # the moment it flips (MaxRL's K stays binary, RLOO/GRPO go shaped)
        success_grid = reached.reshape(BATCH_SIZE, CURRENT_GROUP_SIZE).astype(np.float32)
        K_per_group = success_grid.sum(axis=1) # (B,) successes per maze

        # at GROUP_SIZE=32 every group already IS 32 samples of one maze,
        # so "pass@32 over the batch" costs zero extra rollouts — it's just a reduction over
        # the success grid we already computed for the advantage
        train_pass_1 = float(reached.mean())            # mean over all N rollouts
        train_pass_G = float((K_per_group >= 1).mean()) # any-of-G, per maze

        # the two dead populations. binary reward => all-fail and all-succeed groups both have
        # sigma = 0 AND R - mu = 0, so GRPO's advantage is identically zero on both and they
        # contribute no gradient at all. MaxRL still learns from K=G (each success gets 1/K,
        # sums to 1) -> as success climbs frac_K_all grows, GRPO's effective batch shrinks,
        # and that's the mechanism behind the crossover we're looking for
        frac_K_zero = float((K_per_group == 0).mean())
        frac_K_all  = float((K_per_group == CURRENT_GROUP_SIZE).mean())


        p0_logit, p0 = None, None
        if USE_CRITIC:
            # every rollout in a group starts from the same state, so value_steps[0] holds one
            # copy of that group's V(s_0) per rollout -> no separate forward pass needed
            p0_logit = value_steps[0]                 # (N,) with grad
            p0 = torch.sigmoid(p0_logit).detach()     # normalizers must not backprop into the critic
        critic_ready = USE_CRITIC and global_step >= CRITIC_WARMUP

        value_term = torch.zeros((), device=device) 

        if ALGORITHM == "RLOO":
            if critic_ready:
                # the leave-one-out mean was only ever an estimate of E[R | s_0].
                # V(s_0) estimates the same quantity from one rollout instead of G-1 others
                adv_t = adv_reward - p0
                policy_loss = -(adv_t * sum_logp).mean()
            else:
                # leave-one-out: creates (effectively) a copy of each row but deletes i -> leaving one out,
                # then subtracts the mean of the others to use as baseline
                loo_mean = (R.sum(axis=1, keepdims=True) - R) / max(CURRENT_GROUP_SIZE - 1, 1)
                adv = (R - loo_mean).reshape(-1)
                adv_t = torch.from_numpy(adv.astype(np.float32)).to(device)
                # sum_logp is the per-rollout sum of log-probs (or .mean() for length-normalized)
                # since loss = -pi_theta(a_t | s_t) * A_i from the policy gradient theorem
                policy_loss = -(adv_t * sum_logp).mean()
        elif ALGORITHM == "GRPO":
            if critic_ready:
                # binary reward => Var[R | s_0] = p(1-p), so the critic's mean pins the normalizer too
                # and GRPO needs no second-moment head
                std = torch.sqrt(torch.clamp(p0 * (1.0 - p0), min=1e-4))
                adv_t = (adv_reward - p0) / (std + 1e-4)
                policy_loss = -(adv_t * sum_logp).mean()
            else:
                # apply z-score standardization within each group + add a 1e-4 epsilon to prevent dividing by 0
                g_mean = R.mean(axis=1, keepdims=True)
                g_std = R.std(axis=1, keepdims=True)
                adv = ((R - g_mean) / (g_std + 1e-4)).reshape(-1)
                adv_t = torch.from_numpy(adv.astype(np.float32)).to(device)
                policy_loss = -(adv_t * sum_logp).mean()
        elif ALGORITHM == "MaxRL":
            if critic_ready:
                # 1/K was a plug-in estimate of 1/p with p ≈ K/G, so G*V(s_0) substitutes for K.
                # the G factor keeps the advantage scale matched to the group runs — without it the
                # effective learning rate jumps 8x and the comparison is confounded
                p_floor = p0.clamp(min=VALUE_FLOOR)
                adv_t = adv_reward / (CURRENT_GROUP_SIZE * p_floor)
                policy_loss = -(adv_t * sum_logp).sum() / BATCH_SIZE
            else:
                # success_grid / K_per_group come from up top now so every algorithm logs them
                K = K_per_group[:, None] # (B,1) to broadcast back against success_grid (B,G)
                # successes are scaled down inversely by how common success was in the group (1/K);
                # failed traj or batches carry an advantage of 0
                adv = np.where((success_grid > 0) & (K > 0), 1.0 / np.maximum(K, 1.0), 0.0).reshape(-1)
                adv_t = torch.from_numpy(adv.astype(np.float32)).to(device)
                policy_loss = -(adv_t * sum_logp).sum() / BATCH_SIZE
        elif ALGORITHM == "REINFORCE":
            # Calculate discounted reward by iterating in reverse, for all N rollouts at once
            # Horner's method-style G_t = r_t + gamma * G_{t+1}
            # zero out post-done (masked) rewards first so G doesn't pick up junk if something leaks past done
            rew_masked = rew * mask
            returns = torch.zeros_like(rew_masked)
            G = torch.zeros(N, device=device)
            for t in range(rew_masked.size(0) - 1, -1, -1):
                G = rew_masked[t] + GAMMA * G
                returns[t] = G # builds discounted returns in forward-temporal order as we walk back

            if USE_BASELINE:
                # Concatenate / stack the list of per-step value tensors into a continuous (T, N)
                # tensor to align dimensionally with the discounted returns
                values = torch.stack(value_steps) # (T, N) with grad
                # Zip-style: each logprob with its corresponding return / value
                # .detach() so critic error doesn't leak into the policy gradient
                advantage = returns - values.detach()
                # huber (smooth L1) value loss — more robust under sparse/spiky returns than plain mse
                # summed over each rollout's real steps then averaged across rollouts
                v_loss = F.smooth_l1_loss(values, returns, beta=1.0, reduction="none")
                value_term = (v_loss * mask).sum(dim=0).mean()
            else:
                advantage = returns # vanilla REINFORCE just uses the raw discounted return G_t

            # since loss = -pi_theta(a_t | s_t) * G_t (or A_t) from policy gradient theorem
            policy_loss = -(logp * advantage * mask).sum(dim=0).mean()
        else:
            raise ValueError(f"Unknown ALGORITHM specified: {ALGORITHM}")
        if USE_CRITIC:
            # target = did THIS rollout succeed. all G rollouts of a maze share s_0, so BCE over
            # the batch regresses V(s_0) onto the group's realized K/G — the very statistic the
            # group methods obtain by brute force
            value_term = F.binary_cross_entropy_with_logits(p0_logit, r_bin)
        # final loss = policy + (optional critic) - entropy bonus
        loss = policy_loss - ENTROPY_COEFF * entropy_bonus
        if USE_CRITIC and not critic_ready:
            # policy sits still while the critic learns what a solvable maze looks like.
            # unscaled because CRITIC_COEFF exists to stop the critic drowning out the policy,
            # which is moot while the policy isn't learning
            loss = value_term
        elif need_critic:
            # Sharing loss backprop for efficiency, learning the same representation of the maze
            loss = loss + CRITIC_COEFF * value_term

        # a NaN/inf loss means the next step writes NaN into every weight. checked BEFORE backward
        # so the saved checkpoint is the last good one, not a NaN tensor
        if not torch.isfinite(loss):
            crashed, crash_reason = True, "nonfinite_loss"
            print(f"[crash] non-finite loss at update {global_step}", flush=True)
            break

        # whole batch is one graph now, so it's a single backward + step
        # (replaces the old gradient accumulation: /BATCH_SIZE so summed grads = MEAN grad over the batch)
        optimizer.zero_grad()
        loss.backward()
        if USE_CRITIC and not critic_ready:
            # critic-only phase: keep value gradients out of the BC-warm-started shared trunk
            for pname, p in model.named_parameters():
                if not pname.startswith(("fc_critic", "value_head")) and p.grad is not None:
                    p.grad = None

        optimizer.step()
        global_step += 1

        # --- metrics (all detached and cheap) ---
        episode_reward = total_reward.mean().item() # mean reward across batch
        mean_entropy = entropy_bonus.item()
        mean_steps = lengths.mean().item()
        batch_c_loss = value_term.item() if need_critic else 0.0

        # Success requirements — fraction of rollouts that actually reached the goal
        is_success = float(reached.mean())
        success_history.append(is_success)

        # Create rolling window
        rolling_window = success_history[-100:] # go from last 100 to end
        rolling_success_rate = np.mean(rolling_window) * 100

        # collapse = rolling success falls 20+ points below this run's own best. far outside noise:
        # per-update success moves a few points from maze sampling alone, and the 100-update mean
        # cuts that ~10x. best only tracked once the window is full so one lucky early update
        # can't set an unreachable bar
        if global_step >= 100:
            best_rolling = max(best_rolling, rolling_success_rate)
        if global_step >= CRASH_WARMUP and rolling_success_rate < best_rolling - CRASH_DROP:
            crashed, crash_reason = True, "collapse"
            print(f"[crash] rolling success {rolling_success_rate:.1f} fell from best "
                  f"{best_rolling:.1f} at update {global_step}", flush=True)
            break
        # update 1's rollouts ran BEFORE any gradient step, so success_history[0] is the warm start's own
        # success. falling below half of it means the run destroyed the policy it started from.
        # skipped for weak starts (<10%) where half of a tiny number is just noise
        start_success = success_history[0] * 100
        if (global_step >= CRASH_WARMUP_START and start_success >= 10.0
                and rolling_success_rate < 0.5 * start_success):
            crashed, crash_reason = True, "collapse_below_start"
            print(f"[crash] rolling success {rolling_success_rate:.1f} is under half the warm start's "
                  f"{start_success:.1f} at update {global_step}", flush=True)
            break

        # is the critic predicting THIS maze's difficulty, or just the global success rate?
        # (most meaningful at G>1, where k_grp is a real rate rather than a single 0/1 draw)
        critic_mae, critic_corr, floor_frac = 0.0, 0.0, 0.0
        if USE_CRITIC:
            p_grp = p0.view(BATCH_SIZE, CURRENT_GROUP_SIZE)[:, 0].cpu().numpy()
            k_grp = reached.reshape(BATCH_SIZE, CURRENT_GROUP_SIZE).mean(axis=1)
            critic_mae = float(np.abs(p_grp - k_grp).mean())
            critic_corr = float(np.corrcoef(p_grp, k_grp)[0, 1]) if p_grp.std() > 1e-6 else 0.0
            floor_frac = float((p0 <= VALUE_FLOOR).float().mean())

        if global_step % EVAL_INTERVAL == 0:
            print(f"\n--- Running Three-Metric Validation Suite Checkpoint at Step {global_step} ---")
            greedy_stats = evaluate(
                model, val_env, encode_as_2d_channels,
                num_mazes=NUM_VAL_MAZES, mode=EvalMode.GREEDY,
                max_steps=MAX_STEPS, modeltype="CNN",
                fixed_mazes=fixed_val_mazes, return_stats=True,
            )
            val_greedy_rate = greedy_stats["rate"]
            
            val_pass_k = evaluate(model, val_env, encode_as_2d_channels, num_mazes=NUM_VAL_MAZES, mode=EvalMode.PASS_K, N=10, max_steps=MAX_STEPS, modeltype="CNN", fixed_mazes=fixed_val_mazes)
            
            val_mean_1 = evaluate(model, val_env, encode_as_2d_channels, num_mazes=NUM_VAL_MAZES, mode=EvalMode.MEAN_K, N=16, max_steps=MAX_STEPS, modeltype="CNN", fixed_mazes=fixed_val_mazes)

            print(f"Validation Rates -> Greedy: {val_greedy_rate:.1f}% | Stochastic Pass@10: {val_pass_k:.1f}% | Stochastic Mean@1: {val_mean_1:.1f}%\n")

            wandb.log({
                "val_greedy_success_rate": val_greedy_rate,
                "val_greedy_timeout_frac": greedy_stats["timeout_frac"],
                "val_greedy_wrong_stop_frac": greedy_stats["wrong_stop_frac"],
                "val_stochastic_pass_10_rate": val_pass_k,
                "val_stochastic_mean_1_rate": val_mean_1,
                "global_step": global_step
            })

        if global_step % LOG_INTERVAL == 0:
            print(f"Update {global_step:04d} | Reward: {episode_reward:.2f} | Rolling Success: {rolling_success_rate:.1f}% | Steps: {mean_steps:.1f} | Entropy: {mean_entropy:.4f}")
            if USE_CRITIC:
                print(f"   critic -> BCE: {batch_c_loss:.4f} | MAE vs K/G: {critic_mae:.3f} | corr: {critic_corr:+.3f} | floored: {floor_frac:.1%}")
            # Critic Loss — now covers USE_CRITIC runs, not just REINFORCE + baseline
            c_loss = batch_c_loss if need_critic else 0.0
            wandb.log({
                "mean_reward": episode_reward,
                "rolling_train_success_rate": rolling_success_rate,
                # pass@1 / pass@32 measured on the training batch
                # rolling_train_success_rate above is already pass@1 smoothed over 100 updates;
                # read the crossover off that one, the raw per-update value is too noisy at B=32
                "train_pass_1": train_pass_1,
                "train_pass_G": train_pass_G,
                "frac_K_zero": frac_K_zero,
                "frac_K_all": frac_K_all,
                "K_mean": float(K_per_group.mean()),
                "response_length": mean_steps,
                "policy_entropy": mean_entropy,
                "critic_value_loss": c_loss,
                "critic_mae_vs_group": critic_mae,
                "critic_corr_vs_group": critic_corr,
                "critic_floor_frac": floor_frac,
                "global_step": global_step
            })
        if global_step % 250 == 0:
            # mid-run snapshot - these runs are 45-70 min and Colab drops sessions, so a
            # disconnect at update 1900 currently costs the whole run. W&B curves survive a
            # disconnect on their own; the weights don't
            torch.save(model.state_dict(), out_path)

        # periodic ETA. the rate is averaged over the WHOLE run rather than the last window:
        # eval fires every EVAL_INTERVAL and cudnn autotunes on the first few updates, so short
        # windows read jumpy, while the per-update cost is otherwise flat here
        now = time.time()
        if now - t_last_report >= PROGRESS_EVERY_S:
            done = update + 1
            rate = (now - t_start) / done
            eta_m = (TOTAL_UPDATES - done) * rate / 60.0
            print(f"[progress] {done}/{TOTAL_UPDATES} ({100.0*done/TOTAL_UPDATES:.1f}%) | "
                  f"{rate:.3f}s/update | elapsed {(now - t_start)/60:.1f}m | "
                  f"ETA {eta_m:.1f}m (this run)", flush=True)
            t_last_report = now

    
    # the analysis reads these to tell "crashed" from "stalled" without eyeballing curves
    wandb.run.summary["crashed"] = crashed
    wandb.run.summary["crash_reason"] = crash_reason
    wandb.run.summary["final_global_step"] = global_step
    wandb.run.summary["best_rolling_success"] = best_rolling

    # final save - out_path resolved up top so the mid-run snapshot could share it
    torch.save(model.state_dict(), out_path)
    status = f"CRASHED ({crash_reason}) at update {global_step}" if crashed else "complete"
    print(f"{run_name} {status}. Weights saved to {out_path}")

    wandb.finish()
    # handed back so the sweep driver can record which checkpoint belongs to which config
    return run_name, out_path

if __name__ == "__main__":
    import itertools
    ALGOS = ["GRPO", "MaxRL"]

    # every sweep is rollout-matched: BATCH_SIZE * GROUP_SIZE is fixed, so per-update compute stays
    # ~flat and the knob under study is the only thing that changes between runs.
    # 1024 = the Colab scale Week 8 ran at, 256 = the laptop pilot scale (~11 min/run on the i7)
    N_GPU, N_CPU = 1024, 256

    def by_group(Gs, n, **extra):
        # G and B move together so B*G stays at n
        return [{"ALGORITHM": a, "GROUP_SIZE": g, "BATCH_SIZE": n // g, **extra}
                for g, a in itertools.product(Gs, ALGOS)]

    # BC ladder rungs, held-out mean@1 before any RL (assets/ladder_probe.json):
    # s0 1.6% (untrained), s225 18.4%, s250 29.0%, s275 42.2%. the default starter (s300) is 40.4%.
    # s225 first: weakest start that still learned in the pilot, so a MaxRL edge should show there
    # first. s275 last since it's ~the default starter, which Week 8 already ran
    WARM_STARTS = [225, 0, 250, 275]

    # log-scale warm starts: starting accuracy (%) -> the BC step closest to it (assets/ladder_probe.json).
    # s175 for 12%, not s200: same accuracy, but s200 stops on the wrong cell 20% of the time, and that
    # failure mode favors GRPO. both ends run first, so a dropped Colab session still spans the range
    LOG_WARM_STARTS = {3: 100, 75: 1300, 12: 175, 50: 320, 6: 125, 25: 245}

    # laptop grid, lr x4 apart from "dead by update 50" down to "too small to move in 400 updates".
    # crash end first: those runs die early, so they're cheap and sure to finish. stall end last: every
    # one goes the full 400 updates, and if the night runs short the lowest lr is the one to lose
    LRS_GRID = [1.28e-2, 3.2e-3, 8e-4, 2e-4, 5e-5, 1.25e-5, 3.125e-6, 7.8125e-7]
    # (G, lr) cells the first CPU pilot already ran with these exact settings -> in W&B under the
    # cpu_* groups. same code, same seed, so rerunning them is ~4h of laptop for no new information
    PILOT_DONE = ({(g, 5e-5) for g in (4, 8, 16, 32)}
                  | {(16, lr) for lr in (1.25e-5, 2e-4, 8e-4, 3.2e-3)}
                  | {(g, lr) for g in (4, 32) for lr in (2e-4, 8e-4)})
    PILOT = {"TOTAL_UPDATES": 400, "EVAL_INTERVAL": 100, "LOG_INTERVAL": 5, "NUM_VAL_MAZES": 50, "TAG": "cpu"}

    def grid_cells(algo, lrs):
        return [{"ALGORITHM": algo, "GROUP_SIZE": g, "BATCH_SIZE": N_CPU // g, "LEARNING_RATE": lr}
                for lr in lrs for g in (4, 8, 16, 32) if (g, lr) not in PILOT_DONE]

    SWEEPS = {
        # ---- Colab (T4, ~0.37 s/update at 1024 rollouts -> ~30 min per 5000-update run) ----
        # A. best group size for each algorithm at fixed compute. runs first on Colab: it's the one the
        # laptop can't answer at full scale. extremes first; G=32 last since that's Week 8's crossover config
        "groupsize_v1": dict(common={"TOTAL_UPDATES": 5000},
                             runs=by_group([4, 64, 8, 16, 32], N_GPU)),
        # B. does MaxRL gain more than GRPO from a WORSE warm start? the pilot-scale version already exists
        "warmstart_v1": dict(common={"TOTAL_UPDATES": 5000, "GROUP_SIZE": 32, "BATCH_SIZE": 32},
                             runs=[{"ALGORITHM": a, "STARTER": f"maze_CNN_s{s}.pth"}
                                   for s, a in itertools.product(WARM_STARTS, ALGOS)]),

        # B2. final performance vs starting accuracy, on a log scale. one 5000-update run gives both budgets:
        # no lr schedule, so its first 1000 updates ARE a 1000-update run
        "warmstart_log_v1": dict(common={"TOTAL_UPDATES": 5000, "GROUP_SIZE": 32, "BATCH_SIZE": 32},
                                 runs=[{"ALGORITHM": a, "STARTER": f"maze_CNN_s{s}.pth"}
                                       for s, a in itertools.product(LOG_WARM_STARTS.values(), ALGOS)]),
        # B3. laptop backup for B2: same rungs, 1000 updates at 256 rollouts/update. smaller batch than B2,
        # so compare it with itself, not with the Colab curves
        "warmstart_log_cpu": dict(common={**PILOT, "TOTAL_UPDATES": 1000, "GROUP_SIZE": 32, "BATCH_SIZE": 8},
                                  runs=[{"ALGORITHM": a, "STARTER": f"maze_CNN_s{s}.pth"}
                                        for s, a in itertools.product(LOG_WARM_STARTS.values(), ALGOS)]),
        
        # C. the crash edge at full scale, 3 seeds -> a collapse RATE, not one coin flip.
        # the pilot put GRPO's edge at 3.2e-3 (2 of 3 seeds) and MaxRL's at 6.4e-3
        "lr_edge_v1": dict(common={"TOTAL_UPDATES": 3000, "GROUP_SIZE": 32, "BATCH_SIZE": 32}, seeds=[0, 1, 2],
                           runs=[{"ALGORITHM": a, "LEARNING_RATE": lr}
                                 for lr, a in itertools.product([1.6e-3, 3.2e-3, 6.4e-3], ALGOS)]),
        # ---- laptop, pilot scale. one algorithm per terminal: both get ~the same work, and a short
        # night still leaves matched GRPO/MaxRL cells instead of one finished half ----
        # D. G x lr grid (the 24 PILOT_DONE cells come from the first pilot)
        "grid_cpu_GRPO": dict(common=PILOT, runs=grid_cells("GRPO", LRS_GRID)),
        "grid_cpu_MaxRL": dict(common=PILOT, runs=grid_cells("MaxRL", LRS_GRID)),
        # D2. GRPO's edge on seeds 1-2 -> a collapse rate per G. GRPO only: it's the one that dies at
        # 3.2e-3, and most of its runs end by update 50, so this fits after grid_cpu_GRPO
        "grid_cpu_seeds": dict(common=PILOT, seeds=[1, 2],
                               runs=[{"ALGORITHM": "GRPO", "GROUP_SIZE": g, "BATCH_SIZE": N_CPU // g,
                                      "LEARNING_RATE": 3.2e-3} for g in (4, 8, 16, 32)]),
        # ~2 min on the laptop: checks the names, the training loop and the crash path before committing hours
        "smoke": dict(common={"TOTAL_UPDATES": 60, "EVAL_INTERVAL": 30, "NUM_VAL_MAZES": 10,
                              "GROUP_SIZE": 4, "BATCH_SIZE": 8, "TAG": "smoke"},
                      runs=[{"ALGORITHM": a, "STARTER": "maze_CNN_s100.pth"} for a in ALGOS]
                           + [{"ALGORITHM": "GRPO", "LEARNING_RATE": 1.28e-2}]),
    }

    # pick the experiment from the shell -> no edit + push between sessions:
    #   SWEEP=groupsize_v1 python -u train-reinforce.py
    # default is the smoke test, so a bare run can never start a 4-hour sweep by accident
    SWEEP = os.environ.get("SWEEP", "smoke")
    COMMON = {"EVAL_INTERVAL": 50, **SWEEPS[SWEEP]["common"]}
    RUNS = SWEEPS[SWEEP]["runs"]
    # one seed by default. near the crash edge one seed can't tell you a collapse rate
    SEEDS = SWEEPS[SWEEP].get("seeds", [0])

    out_dir = "checkpoints" if os.path.isdir("checkpoints") else "."
    manifest_path = os.path.join(out_dir, f"runs_{SWEEP}.json")

    # resume - a Colab disconnect must not cost the runs that already finished
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else []
    def cfg_key(c):
        return json.dumps({k: v for k, v in c.items()
                           if k not in ("run_name", "checkpoint")}, sort_keys=True)
    done = {cfg_key(m) for m in manifest}

    for seed in SEEDS:
        for run in RUNS:
            cfg = {"WANDB_GROUP": SWEEP, "SEED": seed, **COMMON, **run}
            if cfg_key(cfg) in done:
                print(f"== skipping already-finished run: {cfg}")
                continue
            print(f"\n===== sweep {SWEEP} | run {len(manifest) + 1} | {cfg} =====")
            try:
                name, path = train_reinforce(**cfg)
            except Exception as err:
                # one bad config shouldn't cost you the other runs overnight
                print(f"!! run failed: {type(err).__name__}: {err} -- skipping to next config")
                wandb.finish(exit_code=1)
                continue
            manifest.append({"run_name": name, "checkpoint": path, **cfg})
            with open(manifest_path, "w") as f:
                json.dump(manifest, f, indent=2)

    print(f"\nSweep done: {len(manifest)} runs recorded -> {manifest_path}")
