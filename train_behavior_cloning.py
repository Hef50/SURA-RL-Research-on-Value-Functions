import torch
import random
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import wandb

from environment import MazeEnv
from bfs_expert import bfs, generate_expert_actions
from maze_encodings import encode_as_channels, encode_as_single_array, encode_as_2d_channels
from model import MazeMLP, MazeCNN
from evaluate import evaluate, EvalMode

# SEED SETTING -- setting a seed so the same code will produce same W&B logs -- comment out if needed
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

class MazeDataset(Dataset):
    # Inherits from PyTorch Dataset for efficient Neural Net Training
    def __init__(self, states, actions):
        self.states = states
        self.actions = actions

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]

def collect_expert_data(num_mazes, D, encoding_fn, max_steps=60, use_timestep=True):
    env = MazeEnv(D=D, max_steps=max_steps)
    states = []
    actions = []

    for _ in range(num_mazes):
        maze, start, goal = env.reset()
        cell_path = bfs(maze, start, goal)
        
        if cell_path is None: # just in case maze generated is impossible (tho it shouldn't be)
            continue

        expert_actions = generate_expert_actions(cell_path)

        # Randomized timestep offset. The BFS expert only ever produces SHORTEST paths
        # (median ~8 steps on 8x8, max ~19), so without this BC would only ever see
        # t/max_steps in [0, 0.33] while RL rollouts reach 0.98 - the warm-start would be
        # extrapolating on the brand-new channel from update 1. Sampling an offset covers the
        # full input range with expert-correct labels.

        # Defensible because for this MDP the optimal ACTION is essentially t-independent
        # (follow the shortest path; there is nothing better to do as the clock runs out),
        # while V(s,t) is strongly t-dependent - which is exactly why the timestep matters
        # more for value estimation than for the policy.
        t_offset = int(np.random.randint(0, max(1, max_steps - len(expert_actions))))

        for i, action in enumerate(expert_actions):
            if use_timestep:
                current_state_vector = encoding_fn(env.maze, env.agent_pos, env.goal_pos,
                                                   t=t_offset + i, max_steps=max_steps)
            else:
                # legacy MLP path -- encode_as_channels has no timestep argument
                current_state_vector = encoding_fn(env.maze, env.agent_pos, env.goal_pos)
            # add snapshot to states and actions history list
            states.append(current_state_vector)
            actions.append(int(action)) # turns action into an int to turn into float later for NN training
            env.step(action)
    
    # returns (states tensor, actions tensor) of experts
    # floats for states, long ints for action categories
    return torch.tensor(np.array(states), dtype=torch.float32), torch.tensor(np.array(actions), dtype=torch.long)

def train_behavioral_cloning():
    D = 8
    EPOCHS = 15 # 3 epochs tops out near 64% mean@1, and the warm-start sweep needs a 75% rung
    BATCH_SIZE = 32 # efficient batch without overloading mem
    HIDDEN_DIM = 128 # should be enough to learn parmaeters
    LEARNING_RATE = 0.001
    NUM_TRAIN_MAZES = 750
    NUM_VAL_MAZES = NUM_TRAIN_MAZES // 4 # for 80-20 cross validation
    MAX_STEPS = 60 
    NUM_LAYERS = 2 # tunable knob for MLP, hardcoded to 2 for CNNs in current code
    MODEL_TYPE = "CNN"

    wandb.init(
        project="SURA",
        name=f"BC_{MODEL_TYPE}_{D}x{D}_hd{HIDDEN_DIM}_data{NUM_TRAIN_MAZES} -v3",
        config={                      
            "grid_size": D,
            "model-architecture": MODEL_TYPE,
            "hidden_dim": HIDDEN_DIM,
            "num_layers": NUM_LAYERS, 
            "lr": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "num_train_mazes": NUM_TRAIN_MAZES,
            "encoding": "one-hot-channels",
            "epochs": EPOCHS,
            "max_steps": MAX_STEPS
        },
    )

    print("Collecting expert BFS solves...")

    if MODEL_TYPE == "MLP":
        # For MLP runs:
        # train = expert states tensor
        # for 80-20 cross-validation
        train_states, train_actions = collect_expert_data(num_mazes=NUM_TRAIN_MAZES, D=D, 
                                                          encoding_fn=encode_as_channels, 
                                                          max_steps=MAX_STEPS, 
                                                          use_timestep=False)
        val_states, val_actions = collect_expert_data(num_mazes=NUM_VAL_MAZES, D=D, 
                                                      encoding_fn=encode_as_channels, 
                                                      max_steps=MAX_STEPS, 
                                                      use_timestep=False)
        eval_encoder = encode_as_channels
        model = MazeMLP(input_dim=train_states.shape[1], hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
    elif MODEL_TYPE == "CNN":
        train_states, train_actions = collect_expert_data(num_mazes=NUM_TRAIN_MAZES, D=D, 
                                                          encoding_fn=encode_as_2d_channels, 
                                                          max_steps=MAX_STEPS)
        val_states, val_actions = collect_expert_data(num_mazes=NUM_VAL_MAZES, D=D, 
                                                      encoding_fn=encode_as_2d_channels, 
                                                      max_steps=MAX_STEPS)
        eval_encoder = encode_as_2d_channels
        model = MazeCNN(d=D, hidden_dim=HIDDEN_DIM)
    else:
        raise ValueError(f"Unknown MODEL_TYPE specified: {MODEL_TYPE}")

    train_loader = DataLoader(MazeDataset(train_states, train_actions), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(MazeDataset(val_states, val_actions), batch_size=BATCH_SIZE, shuffle=False)

    val_env = MazeEnv(D=D, max_steps=MAX_STEPS)

    criterion = nn.CrossEntropyLoss()
    # Adaptive Moment Estimation, Learning Rate
    optimizer = optim.Adam(model.parameters(), lr = 0.001)

    global_step = 0
    LOG_INTERVAL_STEPS = 10  # Track and log metrics every 10 gradient steps

    print(f"Dataset compiled: {len(train_states)} train steps, {len(val_states)} validation steps.")
    print("Beginning training loop optimization...")

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        correct_train = 0
        samples_since_last_log = 0

        for batch_states, batch_actions in train_loader:
            optimizer.zero_grad()

            # training batch has expert data
            logits, _ = model(batch_states, need_critic=False)
            # loss var stores pointer to logits and model
            loss = criterion(logits, batch_actions) 

            # loss backward affects gradient accumulators through
            # pointer to logits, which store spointer to hidden layer tensors like model.fc1.weight
            loss.backward()
            optimizer.step()
            global_step += 1 # incremented bc optimizer step is incremented above

            # ladder rung: every 5 steps while quality moves fast (~3% -> ~50% mean@1 between s100 and s325),
            # every 100 after that where it creeps. saving doesn't touch the RNG, so s300 stays the same starter
            if (global_step % 5 == 0 and 90 <= global_step <= 335) or global_step % 100 == 0:
                import os
                _dir = "checkpoints" if os.path.isdir("checkpoints") else "."
                torch.save(model.state_dict(), os.path.join(_dir, f"maze_CNN_s{global_step}.pth"))
            
            # .item() extracts float loss value 
            # total loss = average loss per sample * number of samaples in batch
            total_train_loss += loss.item() * batch_states.size(0)

            # finds top choice, dim =1 -> look horizontally within batches, not vertically across batches (dim=0)
            preds = torch.argmax(logits, dim=1)
            # sums correctness as int
            correct_train += (preds == batch_actions).sum().item()

            # adds the batch size (or less than the batch size if it's at the end)
            samples_since_last_log += batch_states.size(0)

            if global_step % LOG_INTERVAL_STEPS == 0:
                current_step_loss = loss.item()
                current_step_acc = (preds == batch_actions).float().mean().item() * 100

                wandb.log({
                    "train_loss_step": current_step_loss,
                    "train_acc_step": current_step_acc,
                    "total_samples_seen": global_step * BATCH_SIZE,
                    "global_step": global_step
                })
        
        train_loss = total_train_loss / len(train_states)
        train_acc = (correct_train / len(train_states)) * 100

        # VALIDATION PHASE
        model.eval()
        total_val_loss = 0
        correct_val = 0

        with torch.no_grad():
            for batch_states, batch_actions in val_loader:
                logits, _ = model(batch_states, need_critic=False)
                loss = criterion(logits, batch_actions)

                total_val_loss += loss.item() * batch_states.size(0)
                preds = torch.argmax(logits, dim=1)
                correct_val += (preds == batch_actions).sum().item()
            
        val_loss = total_val_loss / len(val_states)
        val_acc = (correct_val / len(val_states)) * 100

        print("Executing physical rollout simulations on validation mazes...")
        greedy_stats = evaluate(
            model, val_env, eval_encoder,
            num_mazes=50, mode=EvalMode.GREEDY,
            max_steps=MAX_STEPS, modeltype=MODEL_TYPE, return_stats=True,
        )
        greedy_success = greedy_stats["rate"]

        stochastic_success = evaluate(
            model, val_env, eval_encoder,
            num_mazes=50, mode=EvalMode.PASS_K, N=10,
            max_steps=MAX_STEPS, modeltype=MODEL_TYPE,
        )

        # epoch + 1 to number at 1
        # :02d to keep columns aligned to 2 digits
        # .nf = fixed point decimal for n places
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}%")
        print(f"        Rollout Success Rates -> Greedy: {greedy_success:.1f}% | Stochastic Pass@10: {stochastic_success:.1f}%")

        wandb.log({
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "greedy_success_rate": greedy_success,
            "stochastic_success_rate": stochastic_success,
            "epoch": epoch + 1,
            "global_step": global_step
        })
    
    import os
    out_name = f"maze_{MODEL_TYPE}.pth"
    out_dir = "checkpoints" if os.path.isdir("checkpoints") else "."
    out_path = os.path.join(out_dir, out_name)
    torch.save(model.state_dict(), out_path)
    print(f"Model weights successfully saved to {out_path}!")

    wandb.finish()

if __name__ == "__main__":
    train_behavioral_cloning()