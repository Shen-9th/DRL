import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import random
import math

from functools import partial

def DQN(env, args):
    if args.c51:
        if args.dueling:
            model = CategoricalDuelingDQN(env, args.noisy, args.sigma_init,
                                          args.Vmin, args.Vmax, args.num_atoms, args.batch_size)
        else:
            model = CategoricalDQN(env, args.noisy, args.sigma_init,
                                   args.Vmin, args.Vmax, args.num_atoms, args.batch_size)
    else:
        if args.dueling:
            model = DuelingDQN(env, args.noisy, args.sigma_init)
        else:
            model = DQNBase(env, args.noisy, args.sigma_init)
            
    return model


class DQNBase(nn.Module):
    """
    Basic DQN + NoisyNet

    Noisy Networks for Exploration
    https://arxiv.org/abs/1706.10295
    
    parameters
    ---------
    env         environment(openai gym)
    noisy       boolean value for NoisyNet. 
                If this is set to True, self.Linear will be NoisyLinear module
    """
    def __init__(self, env, noisy, sigma_init):
        super(DQNBase, self).__init__()
        
        self.input_shape = env.observation_space
        self.num_actions = env.action_space
        self.noisy = noisy

        if noisy:
            self.Linear = partial(NoisyLinear, sigma_init=sigma_init)
        else:
            self.Linear = nn.Linear

        self.flatten = Flatten()
        
        self.features = nn.Sequential(
            nn.Conv2d(self.input_shape[0], 32, kernel_size=8, stride=4),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.fc = nn.Sequential(
            self.Linear(self._feature_size(), 512),
            nn.ReLU(),
            self.Linear(512, self.num_actions)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
    
    def _feature_size(self):
        return self.features(torch.zeros(1, *self.input_shape)).view(1, -1).size(1)
    
    def act(self, state, epsilon):
        """
        Parameters
        ----------
        state       torch.Tensor with appropritate device type
        epsilon     epsilon for epsilon-greedy
        """
        if random.random() > epsilon or self.noisy:  # NoisyNet does not use e-greedy
            with torch.no_grad():
                # state   = state.unsqueeze(0)
                q_value = self.forward(state)
                action = q_value.max(1)[1].data.cpu().numpy()
        else:
            action = [random.randrange(self.num_actions) for _ in range(state.size(0))] 
        return action
        
    def update_noisy_modules(self):
        if self.noisy:
            self.noisy_modules = [module for module in self.modules() if isinstance(module, NoisyLinear)]
    
    def sample_noise(self):
        for module in self.noisy_modules:
            module.sample_noise()

    def remove_noise(self):
        for module in self.noisy_modules:
            module.remove_noise()


class DuelingDQN(DQNBase):
    """
    Dueling Network Architectures for Deep Reinforcement Learning
    https://arxiv.org/abs/1511.06581
    """
    def __init__(self, env, noisy, sigma_init):
        super(DuelingDQN, self).__init__(env, noisy, sigma_init)
        
        self.advantage = self.fc

        self.value = nn.Sequential(
            self.Linear(self._feature_size(), 512),
            nn.ReLU(),
            self.Linear(512, 1)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        advantage = self.advantage(x)
        value = self.value(x)
        return value + advantage - advantage.mean(1, keepdim=True)

class CategoricalDQN(DQNBase):
    """
    A Distributional Perspective on Reinforcement Learning
    https://arxiv.org/abs/1707.06887
    """

    def __init__(self, env, noisy, sigma_init, Vmin, Vmax, num_atoms, batch_size):
        super(CategoricalDQN, self).__init__(env, noisy, sigma_init)
    
        support = torch.linspace(Vmin, Vmax, num_atoms)
        offset = torch.linspace(0, (batch_size - 1) * num_atoms, batch_size).long()\
            .unsqueeze(1).expand(batch_size, num_atoms)

        self.register_buffer('support', support)
        self.register_buffer('offset', offset)
        self.num_atoms = num_atoms

        self.fc = nn.Sequential(
            self.Linear(self._feature_size(), 512),
            nn.ReLU(),
            self.Linear(512, self.num_actions * self.num_atoms),
        )

        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.softmax(x.view(-1, self.num_atoms))
        x = x.view(-1, self.num_actions, self.num_atoms)
    
    def act(self, state, epsilon):
        """
        Parameters
        ----------
        state       torch.Tensor with appropritate device type
        epsilon     epsilon for epsilon-greedy
        """
        if random.random() > epsilon or self.noisy:  # NoisyNet does not use e-greedy
            with torch.no_grad():
                # state   = state.unsqueeze(0)
                q_dist = self.forward(state)
                q_value = (q_dist * self.support).sum(2)
                action = q_value.max(1)[1].data.cpu().numpy()  # q_value.max(1)[1].item()  # q_value.max(1)[1].data.cpu().numpy()
        else:
            action = [random.randrange(self.num_actions) for _ in range(state.size(0))] 
        return action


class CategoricalDuelingDQN(CategoricalDQN):

    def __init__(self, env, noisy, sigma_init, Vmin, Vmax, num_atoms, batch_size):
        super(CategoricalDuelingDQN, self).__init__(env, noisy, sigma_init, Vmin, Vmax, num_atoms, batch_size)
        
        self.advantage = self.fc

        self.value = nn.Sequential(
            self.Linear(self._feature_size(), 512),
            nn.ReLU(),
            self.Linear(512, num_atoms)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.flatten(x)

        advantage = self.advantage(x).view(-1, self.num_actions, self.num_atoms)
        value = self.value(x).view(-1, 1, self.num_atoms)

        x = value + advantage - advantage.mean(1, keepdim=True)
        x = self.softmax(x.view(-1, self.num_atoms))
        x = x.view(-1, self.num_actions, self.num_atoms)
        return x


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class NoisyLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma_init):
        super(NoisyLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.sigma_init = sigma_init

        self.weight_mu = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.FloatTensor(out_features, in_features))
        self.register_buffer('weight_epsilon', torch.FloatTensor(out_features, in_features))

        self.bias_mu = nn.Parameter(torch.FloatTensor(out_features))
        self.bias_sigma = nn.Parameter(torch.FloatTensor(out_features))
        self.register_buffer('bias_epsilon', torch.FloatTensor(out_features))

        self.register_buffer('sample_weight_in', torch.FloatTensor(in_features))
        self.register_buffer('sample_weight_out', torch.FloatTensor(out_features))
        self.register_buffer('sample_bias_out', torch.FloatTensor(out_features))

        self.reset_parameters()
        self.sample_noise()

    def forward(self, x):
        if self.training:
            weight = self.weight_mu + self.weight_sigma.mul(self.weight_epsilon)
            bias = self.bias_mu + self.bias_sigma.mul(self.bias_epsilon)
        else:
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(x, weight, bias)

    def reset_parameters(self):
        mu_range = 1 / math.sqrt(self.weight_mu.size(1))

        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.sigma_init / math.sqrt(self.weight_sigma.size(1)))

        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.sigma_init / math.sqrt(self.bias_sigma.size(0)))

    def sample_noise(self):
        self.sample_weight_in = self._scale_noise(self.sample_weight_in)
        self.sample_weight_out = self._scale_noise(self.sample_weight_out)
        self.sample_bias_out = self._scale_noise(self.sample_bias_out)

        self.weight_epsilon.copy_(self.sample_weight_out.ger(self.sample_weight_in))
        self.bias_epsilon.copy_(self.sample_bias_out)

    def _scale_noise(self, x):
        x = x.normal_()
        x = x.sign().mul(x.abs().sqrt())
        return x


class QattenMixingNetwork(nn.Module):
    def __init__(self, n_agents, state_dim, embed_dim=64, num_heads=4):
        super(QattenMixingNetwork, self).__init__()

        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.query_embed = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.key_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.value_embed = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        self.hyper_w = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, n_agents)
        )

        self.V = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1)
        )

        self.lambda_net = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_heads)
        )

    def forward(self, q_values, state):
        batch_size = q_values.size(0)
        n_agents = q_values.size(1)

        if n_agents != self.n_agents:
            return self._forward_dynamic(q_values, state, n_agents)

        q_values = q_values.view(batch_size, n_agents, 1)

        query = self.query_embed(state)
        query = query.view(batch_size, self.num_heads, self.head_dim)

        keys = self.key_embed(q_values)
        keys = keys.view(batch_size, n_agents, self.num_heads, self.head_dim)
        keys = keys.permute(0, 2, 1, 3)

        values = self.value_embed(q_values)
        values = values.view(batch_size, n_agents, self.num_heads, self.head_dim)
        values = values.permute(0, 2, 1, 3)

        attention_scores = torch.einsum('bhd,bhnd->bhn', query, keys)
        attention_scores = attention_scores / math.sqrt(self.head_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)

        attended_values = torch.einsum('bhn,bhnd->bhd', attention_weights, values)
        attended_values = attended_values.view(batch_size, self.embed_dim)

        lambdas = torch.abs(self.lambda_net(state))
        lambdas = lambdas / (lambdas.sum(dim=-1, keepdim=True) + 1e-8)

        w = torch.abs(self.hyper_w(state))
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)

        q_values_flat = q_values.view(batch_size, n_agents)
        weighted_q = (w * q_values_flat).sum(dim=-1, keepdim=True)

        v = self.V(state)

        attention_contrib = (lambdas.unsqueeze(-1) * attended_values.view(batch_size, self.num_heads, self.head_dim)).sum(dim=1)
        attention_scalar = attention_contrib.mean(dim=-1, keepdim=True)

        q_tot = weighted_q + v + 0.1 * attention_scalar

        return q_tot

    def _forward_dynamic(self, q_values, state, n_agents):
        batch_size = q_values.size(0)

        q_values = q_values.view(batch_size, n_agents, 1)

        query = self.query_embed(state)
        query = query.view(batch_size, self.num_heads, self.head_dim)

        keys = self.key_embed(q_values)
        keys = keys.view(batch_size, n_agents, self.num_heads, self.head_dim)
        keys = keys.permute(0, 2, 1, 3)

        values = self.value_embed(q_values)
        values = values.view(batch_size, n_agents, self.num_heads, self.head_dim)
        values = values.permute(0, 2, 1, 3)

        attention_scores = torch.einsum('bhd,bhnd->bhn', query, keys)
        attention_scores = attention_scores / math.sqrt(self.head_dim)
        attention_weights = F.softmax(attention_scores, dim=-1)

        attended_values = torch.einsum('bhn,bhnd->bhd', attention_weights, values)
        attended_values = attended_values.view(batch_size, self.embed_dim)

        lambdas = torch.abs(self.lambda_net(state))
        lambdas = lambdas / (lambdas.sum(dim=-1, keepdim=True) + 1e-8)

        hyper_w_out = torch.abs(self.hyper_w(state))
        w = hyper_w_out[:, :n_agents]
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-8)

        q_values_flat = q_values.view(batch_size, n_agents)
        weighted_q = (w * q_values_flat).sum(dim=-1, keepdim=True)

        v = self.V(state)

        attention_contrib = (lambdas.unsqueeze(-1) * attended_values.view(batch_size, self.num_heads, self.head_dim)).sum(dim=1)
        attention_scalar = attention_contrib.mean(dim=-1, keepdim=True)

        q_tot = weighted_q + v + 0.1 * attention_scalar

        return q_tot


class QattenAgent:
    def __init__(self, env, args, n_agents):
        self.n_agents = n_agents
        self.state_dim = 5 * n_agents + 2
        self.args = args

        self.agent_model = DQN(env, args)
        self.target_agent_model = DQN(env, args)

        self.mixing_network = QattenMixingNetwork(
            n_agents=n_agents,
            state_dim=self.state_dim,
            embed_dim=args.qatten_embed_dim if hasattr(args, 'qatten_embed_dim') else 64,
            num_heads=args.qatten_num_heads if hasattr(args, 'qatten_num_heads') else 4
        )

        self.target_mixing_network = QattenMixingNetwork(
            n_agents=n_agents,
            state_dim=self.state_dim,
            embed_dim=args.qatten_embed_dim if hasattr(args, 'qatten_embed_dim') else 64,
            num_heads=args.qatten_num_heads if hasattr(args, 'qatten_num_heads') else 4
        )

        self.target_agent_model.load_state_dict(self.agent_model.state_dict())
        self.target_mixing_network.load_state_dict(self.mixing_network.state_dict())

    def to(self, device):
        self.agent_model = self.agent_model.to(device)
        self.target_agent_model = self.target_agent_model.to(device)
        self.mixing_network = self.mixing_network.to(device)
        self.target_mixing_network = self.target_mixing_network.to(device)
        return self

    def parameters(self):
        return list(self.agent_model.parameters()) + list(self.mixing_network.parameters())

    def update_target(self):
        self.target_agent_model.load_state_dict(self.agent_model.state_dict())
        self.target_mixing_network.load_state_dict(self.mixing_network.state_dict())

    def sample_noise(self):
        if hasattr(self.agent_model, 'sample_noise'):
            self.agent_model.sample_noise()
        if hasattr(self.target_agent_model, 'sample_noise'):
            self.target_agent_model.sample_noise()

    def update_noisy_modules(self):
        if hasattr(self.agent_model, 'update_noisy_modules'):
            self.agent_model.update_noisy_modules()
        if hasattr(self.target_agent_model, 'update_noisy_modules'):
            self.target_agent_model.update_noisy_modules()
