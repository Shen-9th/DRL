import torch
import torch.optim as optim
import torch.nn.functional as F

import time, os
import numpy as np
from env import PanicEnv, Radius
from collections import deque

from common.utils import format_time, get_initial_state, add_state, recent_state, del_record, epsilon_scheduler, beta_scheduler, update_target, print_log, load_model, save_model, save_best_model
from model import DQN, QattenAgent


class QattenReplayBuffer:
    def __init__(self, capacity, n_agents):
        self.capacity = capacity
        self.n_agents = n_agents
        self.buffer = []
        self.position = 0

    def push(self, states, actions, reward, next_states, global_state, next_global_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (states, actions, reward, next_states, global_state, next_global_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states_batch = []
        actions_batch = []
        rewards_batch = []
        next_states_batch = []
        global_states_batch = []
        next_global_states_batch = []
        dones_batch = []

        for item in batch:
            states, actions, reward, next_states, global_state, next_global_state, done = item
            states_batch.append(states)
            actions_batch.append(actions)
            rewards_batch.append(reward)
            next_states_batch.append(next_states)
            global_states_batch.append(global_state)
            next_global_states_batch.append(next_global_state)
            dones_batch.append(done)

        return (
            states_batch,
            actions_batch,
            np.array(rewards_batch),
            next_states_batch,
            np.array(global_states_batch),
            np.array(next_global_states_batch),
            np.array(dones_batch)
        )

    def __len__(self):
        return len(self.buffer)


def train_qatten(env, args, writer):
    n_agents = env.get_num_total_leaders()
    state_dim = 5 * n_agents + 2

    qatten_agent = QattenAgent(env, args, n_agents).to(args.device)

    if args.noisy:
        qatten_agent.update_noisy_modules()

    epsilon_by_frame = epsilon_scheduler(args.eps_start, args.eps_final, args.eps_decay)

    replay_buffer = QattenReplayBuffer(args.buffer_size, n_agents)

    optimizer = optim.Adam(qatten_agent.parameters(), lr=args.lr)

    reward_list, length_list, loss_list = [], [], []
    episode_reward = 0
    episode_length = 0
    episode = 0
    best_avg_reward = float('-inf')

    train_start_time = time.time()
    eval_start_time = time.time()
    prev_time = time.time()
    prev_frame = 1

    state_buffer = deque(maxlen=args.action_repeat)
    state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)

    episode_states = []
    episode_actions = []
    episode_rewards = []
    episode_next_states = []
    episode_global_states = []
    episode_dones = []

    for frame_idx in range(1, args.max_frames + 1):
        if args.noisy:
            qatten_agent.sample_noise()

        epsilon = epsilon_by_frame(frame_idx)
        action = qatten_agent.agent_model.act(torch.FloatTensor(state).to(args.device), epsilon)

        next_state, reward, done, end, global_state, mixing_reward = env.step(action, save_screenshots=False)

        episode_states.append(state.copy())
        episode_actions.append(list(action))
        episode_rewards.append(mixing_reward)
        episode_global_states.append(global_state.copy())

        add_state(next_state, state_buffer)
        next_state = recent_state(state_buffer)
        episode_next_states.append(next_state.copy())
        episode_dones.append(float(end))

        r_index = 0
        for r in range(len(done)):
            if done[r] is True:
                state_buffer, _, _, _ = del_record(r_index, state_buffer, None, None, None)
                r_index -= 1
            r_index += 1
        next_state = recent_state(state_buffer)

        state = next_state
        episode_reward += mixing_reward
        episode_length += 1

        if end:
            next_global_state = env.get_global_state()

            for t in range(len(episode_states)):
                t_next = min(t + 1, len(episode_states) - 1)
                next_gs = episode_global_states[t_next] if t < len(episode_states) - 1 else next_global_state

                padded_states = pad_agent_data(episode_states[t], n_agents, env.observation_space)
                padded_next_states = pad_agent_data(episode_next_states[t], n_agents, env.observation_space)
                padded_actions = pad_actions(episode_actions[t], n_agents)
                padded_global_state = pad_global_state(episode_global_states[t], state_dim)
                padded_next_global_state = pad_global_state(next_gs, state_dim)

                replay_buffer.push(
                    padded_states,
                    padded_actions,
                    episode_rewards[t],
                    padded_next_states,
                    padded_global_state,
                    padded_next_global_state,
                    episode_dones[t]
                )

            if args.save_video and episode % 10 == 0:
                evaluate_qatten(env, qatten_agent, args)

            state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)

            episode_states = []
            episode_actions = []
            episode_rewards = []
            episode_next_states = []
            episode_global_states = []
            episode_dones = []

            reward_list.append(episode_reward)
            length_list.append(episode_length)
            writer.add_scalar("data/episode_reward", episode_reward, frame_idx)
            writer.add_scalar("data/episode_length", episode_length, frame_idx)
            episode_reward, episode_length = 0, 0
            episode += 1

        if len(replay_buffer) > args.learning_start and frame_idx % args.train_freq == 0:
            loss = compute_qatten_loss(qatten_agent, replay_buffer, optimizer, args)
            loss_list.append(loss.item())
            writer.add_scalar("data/loss", loss.item(), frame_idx)

        if frame_idx % args.update_target == 0:
            qatten_agent.update_target()

        if frame_idx % args.evaluation_interval == 0:
            current_time = time.time()
            eval_duration = current_time - eval_start_time
            total_duration = current_time - train_start_time

            print_log(frame_idx, prev_frame, prev_time, reward_list, length_list, loss_list)
            print(f"Current round time: {format_time(eval_duration)} | Total time: {format_time(total_duration)}")

            if len(reward_list) > 0:
                avg_reward = np.mean(reward_list)
                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    save_qatten_model(qatten_agent, args, best=True)
                    print("New best average reward: {:.2f}".format(best_avg_reward))
            reward_list.clear(), length_list.clear(), loss_list.clear()
            prev_frame = frame_idx
            prev_time = time.time()
            eval_start_time = time.time()
            save_qatten_model(qatten_agent, args, best=False)

    total_train_time = time.time() - train_start_time
    print("\n" + "="*50)
    print(f"Training complete! Total time: {format_time(total_train_time)}")
    print("="*50 + "\n")
    save_qatten_model(qatten_agent, args, best=False)


def pad_agent_data(data, n_agents, obs_shape):
    padded = np.zeros((n_agents, *obs_shape), dtype=np.float32)
    actual_agents = min(len(data), n_agents)
    padded[:actual_agents] = data[:actual_agents]
    return padded


def pad_actions(actions, n_agents):
    padded = np.zeros(n_agents, dtype=np.int64)
    actual_agents = min(len(actions), n_agents)
    padded[:actual_agents] = actions[:actual_agents]
    return padded


def pad_global_state(global_state, state_dim):
    padded = np.zeros(state_dim, dtype=np.float32)
    actual_dim = min(len(global_state), state_dim)
    padded[:actual_dim] = global_state[:actual_dim]
    return padded


def compute_qatten_loss(qatten_agent, replay_buffer, optimizer, args):
    states_batch, actions_batch, rewards, next_states_batch, global_states, next_global_states, dones = replay_buffer.sample(args.batch_size)

    batch_size = len(states_batch)
    n_agents = qatten_agent.n_agents

    all_q_values = []
    all_next_q_values = []
    all_target_next_q_values = []

    for i in range(batch_size):
        states = torch.FloatTensor(states_batch[i]).to(args.device)
        next_states = torch.FloatTensor(next_states_batch[i]).to(args.device)

        q_values = qatten_agent.agent_model(states)
        all_q_values.append(q_values)

        with torch.no_grad():
            next_q_values = qatten_agent.agent_model(next_states)
            target_next_q_values = qatten_agent.target_agent_model(next_states)
            all_next_q_values.append(next_q_values)
            all_target_next_q_values.append(target_next_q_values)

    chosen_q_values = []
    for i in range(batch_size):
        actions = torch.LongTensor(actions_batch[i]).to(args.device)
        q_vals = all_q_values[i].gather(1, actions.unsqueeze(1)).squeeze(1)
        chosen_q_values.append(q_vals)

    chosen_q_values = torch.stack(chosen_q_values, dim=0)

    global_states_tensor = torch.FloatTensor(global_states).to(args.device)
    next_global_states_tensor = torch.FloatTensor(next_global_states).to(args.device)

    q_tot = qatten_agent.mixing_network(chosen_q_values, global_states_tensor)

    with torch.no_grad():
        next_max_q_values = []
        for i in range(batch_size):
            if args.double:
                next_actions = all_next_q_values[i].max(1)[1]
                next_max_q = all_target_next_q_values[i].gather(1, next_actions.unsqueeze(1)).squeeze(1)
            else:
                next_max_q = all_target_next_q_values[i].max(1)[0]
            next_max_q_values.append(next_max_q)

        next_max_q_values = torch.stack(next_max_q_values, dim=0)

        target_q_tot = qatten_agent.target_mixing_network(next_max_q_values, next_global_states_tensor)

        rewards_tensor = torch.FloatTensor(rewards).to(args.device).unsqueeze(1)
        dones_tensor = torch.FloatTensor(dones).to(args.device).unsqueeze(1)

        target_q_tot = rewards_tensor + args.gamma * target_q_tot * (1 - dones_tensor)

    loss = F.mse_loss(q_tot, target_q_tot)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(qatten_agent.parameters(), 10)
    optimizer.step()

    return loss


def evaluate_qatten(env, qatten_agent, args):
    qatten_agent.agent_model.eval()

    state_buffer = deque(maxlen=args.action_repeat)
    state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)

    while True:
        action = qatten_agent.agent_model.act(torch.FloatTensor(state).to(args.device), 0.)
        next_state, _, done, end, _, _ = env.step(action, save_screenshots=True)
        add_state(next_state, state_buffer)
        next_state = recent_state(state_buffer)

        if end:
            break

        r_index = 0
        for r in range(len(done)):
            if done[r] is True:
                state_buffer, _, _, _ = del_record(r_index, state_buffer, None, None, None)
                r_index -= 1
            r_index += 1
        next_state = recent_state(state_buffer)
        state = next_state

    PanicEnv.display(args.save_video)
    qatten_agent.agent_model.train()


def save_qatten_model(qatten_agent, args, best=False):
    save_dir = args.save_model if hasattr(args, 'save_model') else 'trained_models'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    suffix = '_best' if best else ''
    agent_path = os.path.join(save_dir, f'qatten_agent{suffix}.pth')
    mixing_path = os.path.join(save_dir, f'qatten_mixing{suffix}.pth')

    torch.save(qatten_agent.agent_model.state_dict(), agent_path)
    torch.save(qatten_agent.mixing_network.state_dict(), mixing_path)


def load_qatten_model(qatten_agent, args):
    save_dir = args.load_model if hasattr(args, 'load_model') else 'trained_models'

    agent_path = os.path.join(save_dir, 'qatten_agent.pth')
    mixing_path = os.path.join(save_dir, 'qatten_mixing.pth')

    if os.path.exists(agent_path):
        qatten_agent.agent_model.load_state_dict(torch.load(agent_path, map_location=args.device))
        qatten_agent.target_agent_model.load_state_dict(torch.load(agent_path, map_location=args.device))
    if os.path.exists(mixing_path):
        qatten_agent.mixing_network.load_state_dict(torch.load(mixing_path, map_location=args.device))
        qatten_agent.target_mixing_network.load_state_dict(torch.load(mixing_path, map_location=args.device))


def train(env, args, writer):
    if hasattr(args, 'use_qatten') and args.use_qatten:
        train_qatten(env, args, writer)
        return

    from common.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer

    current_model = DQN(env, args).to(args.device)
    target_model = DQN(env, args).to(args.device)

    if args.noisy:
        current_model.update_noisy_modules()
        target_model.update_noisy_modules()

    if args.load_model:
        load_model(current_model, args)
        load_model(target_model, args)

    epsilon_by_frame = epsilon_scheduler(args.eps_start, args.eps_final, args.eps_decay)
    beta_by_frame = beta_scheduler(args.beta_start, args.beta_frames)

    if args.prioritized_replay:
        replay_buffer = PrioritizedReplayBuffer(args.buffer_size, args.alpha)
    else:
        replay_buffer = ReplayBuffer(args.buffer_size)

    state_buffer = deque(maxlen=args.action_repeat)
    num_leaders = env.get_num_leaders()
    states_deque = [deque(maxlen=args.multi_step) for _ in range(num_leaders)]
    rewards_deque = [deque(maxlen=args.multi_step) for _ in range(num_leaders)]
    actions_deque = [deque(maxlen=args.multi_step) for _ in range(num_leaders)]

    optimizer = optim.Adam(current_model.parameters(), lr=args.lr)

    reward_list, length_list, loss_list = [], [], []
    episode_reward = 0
    episode_length = 0
    episode = 0
    best_avg_reward = float('-inf')

    train_start_time = time.time()
    eval_start_time = time.time()
    prev_time = time.time()
    prev_frame = 1

    state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)
    for frame_idx in range(1, args.max_frames + 1):

        if args.noisy:
            current_model.sample_noise()
            target_model.sample_noise()

        epsilon = epsilon_by_frame(frame_idx)
        action = current_model.act(torch.FloatTensor(state).to(args.device), epsilon)

        next_state, reward, done, end, _, _ = env.step(action, save_screenshots=False)
        add_state(next_state, state_buffer)
        next_state = recent_state(state_buffer)

        for agent_index in range(len(done)):
            states_deque[agent_index].append((state[agent_index]))
            rewards_deque[agent_index].append(reward[agent_index])
            actions_deque[agent_index].append(action[agent_index])
            if len(states_deque[agent_index]) == args.multi_step or done[agent_index]:
                n_reward = multi_step_reward(rewards_deque[agent_index], args.gamma)
                n_state = states_deque[agent_index][0]
                n_action = actions_deque[agent_index][0]
                replay_buffer.push(n_state, n_action, n_reward, next_state[agent_index], np.float32(done[agent_index]))

        r_index = 0
        for r in range(len(done)):
            if done[r] is True:
                state_buffer, states_deque, actions_deque, rewards_deque = del_record(r_index, state_buffer, states_deque, actions_deque, rewards_deque)
                r_index -= 1
            r_index += 1
        next_state = recent_state(state_buffer)

        state = next_state
        episode_reward += np.array(reward).mean()
        episode_length += 1

        if end:
            if args.save_video and episode % 10 == 0:
                evaluate(env, current_model, args)
            state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)
            num_leaders = env.get_num_leaders()
            states_deque = [deque(maxlen=args.multi_step) for _ in range(num_leaders)]
            rewards_deque = [deque(maxlen=args.multi_step) for _ in range(num_leaders)]
            actions_deque = [deque(maxlen=args.multi_step) for _ in range(num_leaders)]
            reward_list.append(episode_reward)
            length_list.append(episode_length)
            writer.add_scalar("data/episode_reward", episode_reward, frame_idx)
            writer.add_scalar("data/episode_length", episode_length, frame_idx)
            episode_reward, episode_length = 0, 0
            episode += 1

        if len(replay_buffer) > args.learning_start and frame_idx % args.train_freq == 0:
            beta = beta_by_frame(frame_idx)
            losses = 0
            for _ in range(1):
                loss = compute_td_loss(current_model, target_model, replay_buffer, optimizer, args, beta)
                losses += loss.item()
            loss_list.append(losses)
            writer.add_scalar("data/loss", loss.item(), frame_idx)

        if frame_idx % args.update_target == 0:
            update_target(current_model, target_model)

        if frame_idx % args.evaluation_interval == 0:
            current_time = time.time()
            eval_duration = current_time - eval_start_time
            total_duration = current_time - train_start_time

            print_log(frame_idx, prev_frame, prev_time, reward_list, length_list, loss_list)
            print(f"Current round time: {format_time(eval_duration)} | Total time: {format_time(total_duration)}")

            if len(reward_list) > 0:
                avg_reward = np.mean(reward_list)
                if avg_reward > best_avg_reward:
                    best_avg_reward = avg_reward
                    save_best_model(current_model, args)
                    print("New best average reward: {:.2f}".format(best_avg_reward))
            reward_list.clear(), length_list.clear(), loss_list.clear()
            prev_frame = frame_idx
            prev_time = time.time()
            eval_start_time = time.time()
            save_model(current_model, args)

    total_train_time = time.time() - train_start_time
    print("\n" + "="*50)
    print(f"Training complete! Total time: {format_time(total_train_time)}")
    print("="*50 + "\n")
    save_model(current_model, args)


def compute_td_loss(current_model, target_model, replay_buffer, optimizer, args, beta=None):
    if args.prioritized_replay:
        state, action, reward, next_state, done, weights, indices = replay_buffer.sample(args.batch_size, beta)
    else:
        state, action, reward, next_state, done = replay_buffer.sample(args.batch_size)
        weights = torch.ones(args.batch_size)

    state = torch.FloatTensor(np.float32(state)).to(args.device)
    next_state = torch.FloatTensor(np.float32(next_state)).to(args.device)
    action = torch.LongTensor(action).to(args.device)
    reward = torch.FloatTensor(reward).to(args.device)
    done = torch.FloatTensor(done).to(args.device)
    weights = torch.FloatTensor(weights).to(args.device)

    if not args.c51:
        q_values = current_model(state)
        target_next_q_values = target_model(next_state)

        q_value = q_values.gather(1, action.unsqueeze(1)).squeeze(1)

        if args.double:
            next_q_values = current_model(next_state)
            next_actions = next_q_values.max(1)[1].unsqueeze(1)
            next_q_value = target_next_q_values.gather(1, next_actions).squeeze(1)
        else:
            next_q_value = target_next_q_values.max(1)[0]

        expected_q_value = reward + (args.gamma ** args.multi_step) * next_q_value * (1 - done)

        loss = F.smooth_l1_loss(q_value, expected_q_value.detach(), reduction='none')
        if args.prioritized_replay:
            prios = torch.abs(loss) + 1e-5
        loss = (loss * weights).mean()

    else:
        q_dist = current_model(state)
        action = action.unsqueeze(1).unsqueeze(1).expand(args.batch_size, 1, args.num_atoms)
        q_dist = q_dist.gather(1, action).squeeze(1)
        q_dist.data.clamp_(0.01, 0.99)

        target_dist = projection_distribution(current_model, target_model, next_state, reward, done,
                                              target_model.support, target_model.offset, args)

        loss = - (target_dist * q_dist.log()).sum(1)
        if args.prioritized_replay:
            prios = torch.abs(loss) + 1e-6
        loss = (loss * weights).mean()

    optimizer.zero_grad()
    loss.backward()
    if args.prioritized_replay:
        replay_buffer.update_priorities(indices, prios.data.cpu().numpy())
    optimizer.step()

    return loss


def projection_distribution(current_model, target_model, next_state, reward, done, support, offset, args):
    delta_z = float(args.Vmax - args.Vmin) / (args.num_atoms - 1)

    target_next_q_dist = target_model(next_state)

    if args.double:
        next_q_dist = current_model(next_state)
        next_action = (next_q_dist * support).sum(2).max(1)[1]
    else:
        next_action = (target_next_q_dist * support).sum(2).max(1)[1]

    next_action = next_action.unsqueeze(1).unsqueeze(1).expand(target_next_q_dist.size(0), 1, target_next_q_dist.size(2))
    target_next_q_dist = target_next_q_dist.gather(1, next_action).squeeze(1)

    reward = reward.unsqueeze(1).expand_as(target_next_q_dist)
    done = done.unsqueeze(1).expand_as(target_next_q_dist)
    support = support.unsqueeze(0).expand_as(target_next_q_dist)

    Tz = reward + args.gamma * support * (1 - done)
    Tz = Tz.clamp(min=args.Vmin, max=args.Vmax)
    b = (Tz - args.Vmin) / delta_z
    l = b.floor().long()
    u = b.ceil().long()

    target_dist = target_next_q_dist.clone().zero_()
    target_dist.view(-1).index_add_(0, (l + offset).view(-1), (target_next_q_dist * (u.float() - b)).view(-1))
    target_dist.view(-1).index_add_(0, (u + offset).view(-1), (target_next_q_dist * (b - l.float())).view(-1))

    return target_dist


def multi_step_reward(rewards, gamma):
    ret = 0.
    for idx, reward in enumerate(rewards):
        ret += reward * (gamma ** idx)
    return ret


def evaluate(env, curr_model, args):
    curr_model.eval()

    state_buffer = deque(maxlen=args.action_repeat)
    states_deque = actions_deque = rewards_deque = None
    state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)
    while True:
        action = curr_model.act(torch.FloatTensor(state).to(args.device), 0.)
        next_state, _, done, end, _, _ = env.step(action, save_screenshots=True)
        add_state(next_state, state_buffer)
        next_state = recent_state(state_buffer)

        if end:
            break
        r_index = 0
        for r in range(len(done)):
            if done[r] is True:
                state_buffer, states_deque, actions_deque, rewards_deque = \
                    del_record(r_index, state_buffer, states_deque, actions_deque, rewards_deque)
                r_index -= 1
            r_index += 1
        next_state = recent_state(state_buffer)

        state = next_state

    PanicEnv.display(args.save_video)
    curr_model.train()
