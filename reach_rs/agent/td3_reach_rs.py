from typing import Any, Dict, Optional, Tuple, Union
import torch
import numpy as np
import pickle
from copy import deepcopy
from reach_rs.agent.base import BaseAgent
from reach_rs.data import Batch, ReplayBuffer
from reach_rs.network import EnsembleCritic, ReachabilityEstimator, TDActorDeter
from reach_rs.utils import BaseNormalizer, DeviceConfig, GaussianNoise, MeanStdNormalizer, PIDLagrangianUpdater, soft_update, to_numpy, to_tensor

class TD3ReachRSAgent(BaseAgent):
    """TD3-Lagrangian with Reach-RS potential-based reward shaping."""

    def __init__(self, config, obs_normalizer: Optional[BaseNormalizer]=None):
        super().__init__()
        agent_cfg = config.agent
        self._tau = agent_cfg.soft_update_tau
        self._gamma = agent_cfg.discount_gamma
        self._ref_discount = agent_cfg.ref_discount
        self._noise = GaussianNoise(sigma=agent_cfg.explore_noise_std)
        self._nstep_return = agent_cfg.nstep_return
        self._policy_noise = agent_cfg.policy_noise
        self._noise_clip = agent_cfg.noise_clip
        self._update_actor_freq = agent_cfg.update_actor_freq
        self._cnt = 0
        self._phi_penalty = agent_cfg.phi_penalty
        action_range = agent_cfg.action_range
        self._act_bias = (action_range[1] + action_range[0]) / 2
        self._act_scale = (action_range[1] - action_range[0]) / 2
        self.obs_normalizer = obs_normalizer or MeanStdNormalizer()
        lagrg_cfg = config.Lagrangian
        self.cost_limit = lagrg_cfg.constraint_threshold
        self.lagrg = lagrg_cfg.init_lagrg
        self.lagrg_updater = PIDLagrangianUpdater(lagrg_cfg.init_lagrg, [lagrg_cfg.KP, lagrg_cfg.KI, lagrg_cfg.KD], lagrg_cfg.max_lambda)
        self.build_networks(config)

    def build_networks(self, config):
        net_cfg = config.network
        self.repr_type = net_cfg.repr_type
        assert self.repr_type == 'TD3ReachRS'
        (s_dim, a_dim) = (net_cfg.s_dim, net_cfg.a_dim)
        self.ref = ReachabilityEstimator(s_dim=s_dim, a_dim=a_dim, hidden_dims=net_cfg.ref_hidden_dim, output_dim=1).to(DeviceConfig.DEVICE)
        self.actor = TDActorDeter(s_dim, a_dim, net_cfg.actor_hidden_dim).to(DeviceConfig.DEVICE)
        self.critic = EnsembleCritic(2, s_dim, a_dim, net_cfg.r_critic_hidden_dim).to(DeviceConfig.DEVICE)
        self.cost_critic = EnsembleCritic(2, s_dim, a_dim, net_cfg.c_critic_hidden_dim).to(DeviceConfig.DEVICE)
        self.ref_optimizer = torch.optim.Adam(self.ref.parameters(), lr=net_cfg.ref_lr)
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=net_cfg.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=net_cfg.critic_lr)
        self.cost_critic_optim = torch.optim.Adam(self.cost_critic.parameters(), lr=net_cfg.critic_lr)
        # Frozen target networks stabilize bootstrapped TD and REF targets.
        self.target_ref = deepcopy(self.ref)
        self.actor_old = deepcopy(self.actor)
        self.critic_old = deepcopy(self.critic)
        self.cost_critic_old = deepcopy(self.cost_critic)
        self.actor_old.train(False)
        self.critic_old.train(False)
        self.cost_critic_old.train(False)
        self.target_ref.train(False)

    def train(self, mode: bool=True):
        self.training = mode
        self.actor.train(mode)
        self.critic.train(mode)
        self.cost_critic.train(mode)
        self.ref.train(mode)

    def save_model(self, model_path):
        torch.save({'actor': self.actor.state_dict(), 'critic': self.critic.state_dict(), 'cost_critic': self.cost_critic.state_dict(), 'ref': self.ref.state_dict()}, f'{model_path}/model.pt')
        with open(f'{model_path}/normalizer.stats', 'wb') as f:
            pickle.dump(self.obs_normalizer.state_dict(), f)

    def load_model(self, model_path):
        models = torch.load(f'{model_path}/model.pt')
        self.actor.load_state_dict(models['actor'])
        self.critic.load_state_dict(models['critic'])
        self.cost_critic.load_state_dict(models['cost_critic'])
        self.ref.load_state_dict(models['ref'])
        self.actor_old.load_state_dict(self.actor.state_dict())
        self.critic_old.load_state_dict(self.critic.state_dict())
        self.cost_critic_old.load_state_dict(self.cost_critic.state_dict())
        self.target_ref.load_state_dict(self.ref.state_dict())
        with open(f'{model_path}/normalizer.stats', 'rb') as f:
            self.obs_normalizer.load_state_dict(pickle.load(f))

    def forward(self, 
                batch: Batch, 
                states: Optional[Any]=None, 
                add_noise: bool=True
                ) -> Tuple[Batch, Optional[Any]]:
        
        model = self.actor
        obs = batch.obs
        logits = model(obs)
        if add_noise and self.training:
            logits += to_tensor(self._noise.sample(list(logits.shape)))
        logits = logits.clamp(-1.0, 1.0)
        logits = self._act_scale * logits + self._act_bias
        return (Batch(act=logits), None)

    def sync_weights(self):
        soft_update(self.actor_old, self.actor, self._tau)
        soft_update(self.critic_old, self.critic, self._tau)
        soft_update(self.cost_critic_old, self.cost_critic, self._tau)
        soft_update(self.target_ref, self.ref, self._tau)

    def process_fn(self, batch: Batch, replay: ReplayBuffer, indices: Optional[np.ndarray]=None) -> Batch:
        batch.obs = self.obs_normalizer(batch.obs)
        batch.obs_next = self.obs_normalizer(batch.obs_next)
        batch.obs = to_tensor(batch.obs)
        batch.act = to_tensor(batch.act)
        batch.obs_next = to_tensor(batch.obs_next)
        batch.rew = to_tensor(batch.rew).unsqueeze(-1)
        batch.cost = to_tensor(batch.cost).unsqueeze(-1)
        batch.terminate = to_tensor(batch.terminate).unsqueeze(-1)
        # Gather contiguous transitions for the N-step critic and REF targets.
        (B, N) = (len(indices), self._nstep_return)
        indices_NxB = [indices]
        for _ in range(N - 1):
            indices_NxB.append((indices_NxB[-1] + 1) % len(replay))
        indices_NxB = np.stack(indices_NxB, axis=0)
        indices_NxB = indices_NxB.reshape((-1,))
        batch_NxB = replay.get_batch(indices_NxB)
        batch_NxB.obs = self.obs_normalizer(batch_NxB.obs)
        batch_NxB.obs_next = self.obs_normalizer(batch_NxB.obs_next)
        batch_NxB.rew = batch_NxB.rew.reshape(N, B, 1)
        batch_NxB.cost = batch_NxB.cost.reshape(N, B, 1)
        batch_NxB.terminate = batch_NxB.terminate.reshape(N, B, 1)
        batch_NxB.trunc = batch_NxB.trunc.reshape(N, B, 1)
        (return_r_NxB, return_c_NxB) = self.compute_nstep_returns(batch_NxB)
        ref_NxB = self.compute_nstep_ref_targets(batch_NxB)
        (batch.return_r, batch.return_c) = (return_r_NxB[0], return_c_NxB[0])
        batch.return_ref = ref_NxB[0]
        return batch

    def compute_nstep_returns(self, batch_NxB: Batch) -> Tuple[np.ndarray, np.ndarray]:
        (N, B) = (batch_NxB.rew.shape[0], batch_NxB.rew.shape[1])
        if len(batch_NxB.obs_next.shape) > 2:
            batch_NxB.obs_next = batch_NxB.obs_next.reshape(N * B, -1)
        returns = []
        for value_type in ['rew', 'cost']:
            value_next = self._next_q(batch_NxB, value_type).reshape(N, B, 1)
            value_next = to_numpy(value_next)
            r_or_c = getattr(batch_NxB, value_type)
            ret = [value_next[-1]]
            if value_type == 'rew':
                phi = to_numpy(self._ref_potential(batch_NxB.obs).reshape(N, B, 1))
                phi_next = to_numpy(self._ref_potential(batch_NxB.obs_next).reshape(N, B, 1))
            for n in reversed(range(N)):
                ret_next = (1 - batch_NxB.trunc[n]) * ret[-1] + batch_NxB.trunc[n] * value_next[n]
                if value_type == 'rew':
                    # With Psi=-REF, PBRS adds alpha[REF(s)-gamma*REF(s')].
                    nonterminal = 1.0 - batch_NxB.terminate[n]
                    shaped_r = r_or_c[n] + self._phi_penalty * (phi[n] - self._gamma * nonterminal * phi_next[n])
                    ret.append(shaped_r + self._gamma * (1 - batch_NxB.terminate[n]) * ret_next)
                else:
                    ret.append(r_or_c[n] + self._gamma * (1 - batch_NxB.terminate[n]) * ret_next)
            ret = np.stack(list(reversed(ret[1:])), 0)
            returns.append(ret)
        return returns

    def compute_nstep_ref_targets(self, batch_NxB: Batch) -> np.ndarray:
        (N, B) = (batch_NxB.rew.shape[0], batch_NxB.rew.shape[1])
        next_ref_prediction = self._ref_potential(batch_NxB.obs_next).reshape(N, B, 1)
        next_ref_prediction = to_numpy(next_ref_prediction)
        c = getattr(batch_NxB, 'cost')
        ref_target = [next_ref_prediction[-1]]
        for n in reversed(range(N)):
            # Time-limit truncations bootstrap; true terminations do not.
            next_ref_target = (1 - batch_NxB.trunc[n]) * ref_target[-1] + batch_NxB.trunc[n] * next_ref_prediction[n]
            ref_target.append(np.maximum(c[n], self._ref_discount * (1 - batch_NxB.terminate[n]) * next_ref_target))
        ref_target = np.stack(list(reversed(ref_target[1:])), 0)
        return ref_target

    def _ref_potential(self, obs) -> torch.Tensor:
        # The frozen actor turns Q_ref(s, a) into a state-only potential.
        with torch.no_grad():
            action = self.actor_old(obs)
            action = self._act_scale * action + self._act_bias
            return self.target_ref(obs, action)

    def _next_q(self, batch: Batch, value_type: str='rew') -> torch.Tensor:
        # TD3 target-policy smoothing is used only for critic bootstrapping.
        with torch.no_grad():
            a_next = self.actor_old(batch.obs_next)
            a_noise = torch.randn(size=a_next.shape, device=a_next.device) * self._policy_noise
            if self._noise_clip > 0.0:
                a_noise = a_noise.clamp(-self._noise_clip, self._noise_clip)
            a_next = (a_next + a_noise).clamp(-1.0, 1.0)
            a_next = self._act_scale * a_next + self._act_bias
            if value_type == 'rew':
                (next_q, _) = self.critic_old(batch.obs_next, a_next).min(dim=1, keepdim=True)
            elif value_type == 'cost':
                (next_q, _) = self.cost_critic_old(batch.obs_next, a_next).max(dim=1, keepdim=True)
        return next_q

    def learn(self, batch: Batch, batch_size: Optional[int]=None) -> Dict[str, Union[float, np.ndarray]]:
        metrics = {}
        met = self.train_ref(batch)
        metrics.update(met)
        met = self.train_actor_critic(batch)
        metrics.update(met)
        return metrics

    def train_ref(self, batch: Batch) -> Dict[str, Union[float, np.ndarray]]:
        metrics = {}
        ref_target = to_tensor(batch.return_ref)
        current_ref = self.ref(batch.obs, batch.act)
        ref_error = current_ref - ref_target
        ref_loss = ref_error.pow(2).sum(-1).mean()
        self.ref_optimizer.zero_grad()
        ref_loss.backward()
        self.ref_optimizer.step()
        metrics['loss/ref_loss'] = ref_loss.item()
        return metrics

    def train_actor_critic(self, batch: Batch) -> Dict[str, Union[float, np.ndarray]]:
        metrics = {}
        weight = getattr(batch, 'weight', 1.0)
        weight = to_tensor(weight)
        target_q_r = to_tensor(batch.return_r)
        target_q_c = to_tensor(batch.return_c)
        current_q_r = self.critic(batch.obs, batch.act)
        current_q_c = self.cost_critic(batch.obs, batch.act)
        # Fit reward and cost critics to their separate N-step targets.
        td_r = current_q_r - target_q_r
        critic_loss = (td_r.pow(2).sum(-1) * weight).mean()
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()
        metrics['loss/critic_r'] = critic_loss.item()
        td_c = current_q_c - target_q_c
        cost_critic_loss = (td_c.pow(2).sum(-1) * weight).mean()
        self.cost_critic_optim.zero_grad()
        cost_critic_loss.backward()
        self.cost_critic_optim.step()
        metrics['loss/critic_c'] = cost_critic_loss.item()
        if self._cnt % self._update_actor_freq == 0:
            # Delayed policy update uses the Lagrangian reward-cost objective.
            act = self.actor(batch.obs) * self._act_scale + self._act_bias
            current_q_r = self.critic(batch.obs, act).mean()
            current_q_c = self.cost_critic(batch.obs, act).mean()
            self.lagrg = self.lagrg_updater.get_lagrg()
            actor_loss = -(current_q_r - self.lagrg * current_q_c)
            self.actor_optim.zero_grad()
            actor_loss.backward()
            self.actor_optim.step()
            self._last_qr = current_q_r.item()
            self._last_qc = current_q_c.item()
            metrics['loss/actor_qr'] = self._last_qr
            metrics['loss/actor_qc'] = self._last_qc
            self.sync_weights()
        self._cnt += 1
        return metrics

    def update_lagrangian_multiplier(self, Jc: int):
        self.lagrg_updater.update(Jc, self.cost_limit)
