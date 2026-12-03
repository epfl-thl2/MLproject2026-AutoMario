import torch
import os, random, numpy as np
from pathlib import Path

from neural import MarioNet
from collections import deque


class Mario:
    def __init__(self, state_dim, action_dim, save_dir, checkpoint=None, learn_every=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.memory = deque(maxlen=100000)
        self.batch_size = 32

        self.exploration_rate = 1
        self.exploration_rate_decay = 0.99999975
        self.exploration_rate_min = 0.1
        self.gamma = 0.9

        self.curr_step = 0
        self.burnin = 1e5
        self.learn_every = learn_every if learn_every is not None else (os.cpu_count() or 12)
        self.sync_every = 1e4   # no. of experiences between Q_target & Q_online sync

        self.save_every = 5e5   # no. of experiences between saving Mario Net
        self.save_dir = save_dir

        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device('cuda:0' if self.use_cuda else 'cpu')

        # Mario's DNN to predict the most optimal action
        self.net = MarioNet(self.state_dim, self.action_dim).float().to(self.device)
        if checkpoint:
            self.load(checkpoint)

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.00025)
        self.loss_fn = torch.nn.SmoothL1Loss()

    def act(self, state):
        """
        Given a single state (4, 84, 84) or a batch of states (N, 4, 84, 84),
        choose epsilon-greedy action(s) using fast vectorized operations.
        """
        is_batched = len(state.shape) == 4
        n_states = state.shape[0] if is_batched else 1

        states_np = state if is_batched else np.expand_dims(state, 0)

        # Vectorized random exploration mask
        explore_mask = np.random.rand(n_states) < self.exploration_rate

        # If any action exploits, compute batched forward pass on GPU
        if not np.all(explore_mask):
            states_tensor = torch.from_numpy(np.asarray(states_np, dtype=np.float32)).to(self.device) / 255.0
            with torch.no_grad():
                action_values = self.net(states_tensor, model='online')
                exploit_actions = torch.argmax(action_values, axis=1).cpu().numpy()
        else:
            exploit_actions = np.zeros(n_states, dtype=np.int64)

        # Sample random actions for exploring slots
        random_actions = np.random.randint(0, self.action_dim, size=n_states)
        chosen_actions = np.where(explore_mask, random_actions, exploit_actions)

        # Decay exploration rate and advance step counters
        self.exploration_rate *= (self.exploration_rate_decay ** n_states)
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        self.curr_step += n_states

        return chosen_actions.tolist() if is_batched else int(chosen_actions[0])

    def cache(self, state, next_state, action, reward, done):
        """
        Store experience to CPU RAM replay buffer as compact uint8 (saves ~16 GB RAM).
        """
        s = np.asarray(state, dtype=np.uint8)
        ns = np.asarray(next_state, dtype=np.uint8)
        self.memory.append((s, ns, int(action), float(reward), bool(done)))

    def recall(self):
        """
        Retrieve a batch of experiences from CPU memory, move ONLY the batch to GPU, and normalize to [0, 1].
        """
        batch = random.sample(self.memory, self.batch_size)
        state, next_state, action, reward, done = zip(*batch)

        state = torch.from_numpy(np.stack(state)).to(self.device, dtype=torch.float32) / 255.0
        next_state = torch.from_numpy(np.stack(next_state)).to(self.device, dtype=torch.float32) / 255.0
        action = torch.tensor(action, dtype=torch.int64, device=self.device)
        reward = torch.tensor(reward, dtype=torch.float32, device=self.device)
        done = torch.tensor(done, dtype=torch.bool, device=self.device)

        return state, next_state, action, reward, done


    def td_estimate(self, state, action):
        current_Q = self.net(state, model='online')[np.arange(0, self.batch_size), action] # Q_online(s,a)
        return current_Q


    @torch.no_grad()
    def td_target(self, reward, next_state, done):
        next_state_Q = self.net(next_state, model='online')
        best_action = torch.argmax(next_state_Q, axis=1)
        next_Q = self.net(next_state, model='target')[np.arange(0, self.batch_size), best_action]
        return (reward + (1 - done.float()) * self.gamma * next_Q).float()


    def update_Q_online(self, td_estimate, td_target) :
        loss = self.loss_fn(td_estimate, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()


    def sync_Q_target(self):
        self.net.target.load_state_dict(self.net.online.state_dict())


    def learn(self):
        if self.curr_step % self.sync_every == 0:
            self.sync_Q_target()

        if self.curr_step % self.save_every == 0:
            self.save()

        if self.curr_step < self.burnin or len(self.memory) < self.batch_size:
            return None, None

        if self.curr_step % self.learn_every != 0:
            return None, None

        # Sample from memory
        state, next_state, action, reward, done = self.recall()

        # Get TD Estimate
        td_est = self.td_estimate(state, action)

        # Get TD Target
        td_tgt = self.td_target(reward, next_state, done)

        # Backpropagate loss through Q_online
        loss = self.update_Q_online(td_est, td_tgt)

        return (td_est.mean().item(), loss)


    def save(self):
        save_path = self.save_dir / f"mario_net_{int(self.curr_step // self.save_every)}.chkpt"
        torch.save(
            dict(
                model=self.net.state_dict(),
                exploration_rate=self.exploration_rate,
                curr_step=self.curr_step
            ),
            save_path
        )
        print(f"MarioNet saved to {save_path} at step {self.curr_step}")

    def load(self, load_path):
        if not load_path.exists():
            raise ValueError(f"{load_path} does not exist")

        ckp = torch.load(load_path, map_location=('cuda' if self.use_cuda else 'cpu'))
        exploration_rate = ckp.get('exploration_rate')
        state_dict = ckp.get('model')

        # Restore step count if saved in checkpoint, otherwise infer from filename
        if 'curr_step' in ckp:
            self.curr_step = int(ckp['curr_step'])
        else:
            import re
            m = re.search(r'mario_net_(\d+)\.chkpt', load_path.name)
            if m:
                self.curr_step = int(m.group(1)) * int(self.save_every)

        print(f"Loading model at {load_path} with step={self.curr_step}, exploration_rate={exploration_rate}")
        self.net.load_state_dict(state_dict)
        self.exploration_rate = exploration_rate
