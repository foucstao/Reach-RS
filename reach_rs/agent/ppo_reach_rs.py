from typing import Optional
import numpy as np
import torch
from reach_rs.agent.ppo_core import _PPOReachRSBase
from reach_rs.data import Batch, ReplayBuffer
from reach_rs.network import Critic, ActorProb, ReachabilityEstimator
from reach_rs.utils import DeviceConfig, to_numpy, to_tensor, assert_finite

class StateReachabilityEstimator(ReachabilityEstimator):
    """State-only REF used as the PPO shaping potential."""

    def __init__(self, s_dim, hidden_dims, output_dim=1):
        super().__init__(s_dim=s_dim, a_dim=0, hidden_dims=hidden_dims, output_dim=output_dim)

    def forward(self, s, a=None):
        return super().forward(s, None)

class PPOReachRSAgent(_PPOReachRSBase):

    def __init__(self, config, obs_normalizer=None):
        super().__init__(config, obs_normalizer=obs_normalizer)

    def build_networks(self, config):
        net_cfg = config.network
        self.repr_type = net_cfg.repr_type
        assert self.repr_type == 'PPOReachRS'
        (s_dim, a_dim) = (net_cfg.s_dim, net_cfg.a_dim)
        self.ref = StateReachabilityEstimator(s_dim=s_dim, hidden_dims=net_cfg.ref_hidden_dim, output_dim=1).to(DeviceConfig.DEVICE)
        self.actor = ActorProb(s_dim, a_dim, net_cfg.actor_hidden_dim).to(DeviceConfig.DEVICE)
        self.critic = Critic(s_dim, 0, net_cfg.r_critic_hidden_dim).to(DeviceConfig.DEVICE)
        self.cost_critic = Critic(s_dim, 0, net_cfg.c_critic_hidden_dim).to(DeviceConfig.DEVICE)
        self.ref_optimizer = torch.optim.Adam(self.ref.parameters(), lr=net_cfg.ref_lr)
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=net_cfg.actor_lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=net_cfg.critic_lr)
        self.cost_critic_optim = torch.optim.Adam(self.cost_critic.parameters(), lr=net_cfg.critic_lr)
        from copy import deepcopy
        # Keep a frozen REF snapshot for targets and a behavior-policy snapshot.
        self.target_ref = deepcopy(self.ref)
        self.actor_old = deepcopy(self.actor)
        self.target_ref.train(False)
        self.actor_old.train(False)

    def process_fn(self, 
                   batch: Batch, 
                   replay: ReplayBuffer, 
                   indices: Optional[np.ndarray]=None
                   ) -> Batch:

        batch.obs = self.obs_normalizer(batch.obs)
        batch.obs_next = self.obs_normalizer(batch.obs_next)
        assert_finite(f'{self.__class__.__name__}.process_fn.obs', batch.obs)
        assert_finite(f'{self.__class__.__name__}.process_fn.obs_next', batch.obs_next)

        # Build REF targets and shaped reward/cost returns before PPO updates.
        ref = self._get_ref_targets(batch)
        assert_finite(f'{self.__class__.__name__}.process_fn.ref_target', ref)
        (return_r, return_c, shaped_rew) = self._get_returns_2(batch)
        assert_finite(f'{self.__class__.__name__}.process_fn.return_r', return_r)
        assert_finite(f'{self.__class__.__name__}.process_fn.return_c', return_c)
        assert_finite(f'{self.__class__.__name__}.process_fn.shaped_rew', shaped_rew)
        batch.ref_target = to_tensor(ref).unsqueeze(-1)
        batch.return_r = to_tensor(return_r).unsqueeze(-1)
        batch.return_c = to_tensor(return_c).unsqueeze(-1)
        batch.obs = to_tensor(batch.obs)
        batch.act = to_tensor(batch.act)
        batch.obs_next = to_tensor(batch.obs_next)
        batch.rew = to_tensor(shaped_rew).unsqueeze(-1)
        batch.cost = to_tensor(batch.cost).unsqueeze(-1)
        batch.terminate = to_tensor(batch.terminate).unsqueeze(-1)
        batch.trunc = to_tensor(batch.trunc).unsqueeze(-1)
        for field in ('obs', 'act', 'obs_next', 'rew', 'cost', 'terminate', 'trunc', 'return_r', 'return_c', 'ref_target'):
            assert_finite(f'{self.__class__.__name__}.process_fn.{field}', getattr(batch, field))
        return batch

    def _state_ref(self, obs) -> torch.Tensor:
        ref = self.target_ref(obs, None)
        assert_finite(f'{self.__class__.__name__}._state_ref', ref)
        return ref

    def _next_ref(self, obs_next: np.ndarray):
        return self._state_ref(obs_next)

    def _get_reward_shaping(self, batch: Batch) -> np.ndarray:
        with torch.no_grad():
            ref_s = self._state_ref(batch.obs)
            ref_s_next = self._next_ref(batch.obs_next)
            ref_s = to_numpy(ref_s).squeeze()
            ref_s_next = to_numpy(ref_s_next).squeeze()
        reward = batch.rew.copy().reshape(-1)
        nonterminal = 1.0 - np.asarray(batch.terminate).reshape(-1).astype(np.float32)
        # With Psi=-REF, PBRS adds alpha[REF(s)-gamma*REF(s')].
        shaped_reward = reward + self._phi_penalty * (ref_s - self._gamma * nonterminal * ref_s_next)
        assert_finite(f'{self.__class__.__name__}._get_reward_shaping', shaped_reward)
        return shaped_reward

    def _get_returns_2(self, batch: Batch):
        shaped_reward = self._get_reward_shaping(batch)
        returns = []
        for value_type in ['rew', 'cost']:
            if value_type == 'rew':
                ret = shaped_reward.copy().reshape(-1)
            else:
                ret = getattr(batch, value_type).copy().reshape(-1)
            for i in reversed(range(len(ret))):
                # Bootstrap at rollout boundaries and time-limit truncations.
                if batch.trunc[i] or i == len(ret) - 1:
                    next_value = self._next_v(batch.obs_next[i:i + 1], value_type=value_type)
                    assert_finite(f'{self.__class__.__name__}._get_returns_2.{value_type}.next_value', next_value)
                    ret[i] += self._gamma * (1 - batch.terminate[i]) * to_numpy(next_value.squeeze())
                else:
                    ret[i] += self._gamma * (1 - batch.terminate[i]) * ret[i + 1]
            returns.append(ret)
        return (returns[0], returns[1], shaped_reward)

    def _get_ref_targets(self, batch: Batch) -> np.ndarray:
        ref = np.zeros_like(batch.cost)
        for i in reversed(range(len(ref))):
            # Max-backup estimates the discounted worst future cost.
            if batch.trunc[i] or i == len(ref) - 1:
                obs_next_i = to_tensor(batch.obs_next[i:i + 1])
                ref_next = self.target_ref(obs_next_i, None)
                assert_finite(f'{self.__class__.__name__}._get_ref_targets.ref_next', ref_next)
                ref_next = to_numpy(ref_next.squeeze())
                ref[i] = np.maximum(batch.cost[i], self._ref_discount * (1 - batch.terminate[i]) * ref_next)
            else:
                ref[i] = np.maximum(batch.cost[i], self._ref_discount * (1 - batch.terminate[i]) * ref[i + 1])
        return ref
