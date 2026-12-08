from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as D
import numpy as np
import pickle
from reach_rs.agent.base import BaseAgent
from reach_rs.data import Batch
from reach_rs.utils import MeanStdNormalizer, PIDLagrangianUpdater, assert_finite, assert_module_finite, soft_update

class _PPOReachRSBase(BaseAgent):
    """Shared PPO-Lagrangian optimization for the state-potential variant."""

    def __init__(self, config, obs_normalizer=None):
        super().__init__()
        agent_cfg = config.agent
        self._tau = agent_cfg.soft_update_tau
        self._gamma = agent_cfg.discount_gamma
        self._ref_discount = agent_cfg.ref_discount
        self._phi_penalty = getattr(agent_cfg, 'phi_penalty', 0.5)
        self._gae_lambda = agent_cfg.gae_lambda
        self._max_grad_norm = agent_cfg.max_grad_norm
        self._clip_ratio_eps = agent_cfg.clip_ratio_eps
        self._dual_clip_ratio = agent_cfg.dual_clip_ratio
        self._entropy_coef = agent_cfg.entropy_coef
        action_range = agent_cfg.action_range
        self._act_bias = (action_range[1] + action_range[0]) / 2
        self._act_scale = (action_range[1] - action_range[0]) / 2
        self.obs_normalizer = obs_normalizer or MeanStdNormalizer()
        lagrg_cfg = config.Lagrangian
        self.cost_limit = lagrg_cfg.constraint_threshold
        self.lagrg = lagrg_cfg.init_lagrg
        self.lagrg_updater = PIDLagrangianUpdater(lagrg_cfg.init_lagrg, [lagrg_cfg.KP, lagrg_cfg.KI, lagrg_cfg.KD], lagrg_cfg.max_lambda)
        self.build_networks(config)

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
        self.target_ref.load_state_dict(self.ref.state_dict())
        with open(f'{model_path}/normalizer.stats', 'rb') as f:
            self.obs_normalizer.load_state_dict(pickle.load(f))

    def forward(self, batch: Batch, states: Optional[Any]=None) -> Tuple[Batch, Optional[Any]]:
        model = self.actor
        (actor_mu, actor_sigma) = model(batch.obs)
        assert_finite(f'{self.__class__.__name__}.forward.actor_mu', actor_mu)
        assert_finite(f'{self.__class__.__name__}.forward.actor_sigma', actor_sigma)
        if torch.any(actor_sigma <= 0):
            raise FloatingPointError(f'{self.__class__.__name__}.forward sigma must be positive')
        policy_dist = D.Independent(D.Normal(actor_mu, actor_sigma), 1)
        act = policy_dist.sample()
        act = act.clamp(-1.0, 1.0)
        log_p_act = policy_dist.log_prob(act)
        assert_finite(f'{self.__class__.__name__}.forward.act_normed', act)
        assert_finite(f'{self.__class__.__name__}.forward.log_p_act', log_p_act)
        act = self._act_scale * act + self._act_bias
        assert_finite(f'{self.__class__.__name__}.forward.act', act)
        return (Batch(act=act, dist=policy_dist, log_p_act=log_p_act), None)

    def sync_weights(self):
        # Refresh the behavior policy and softly update the REF target snapshot.
        for (o, n) in zip(self.actor_old.parameters(), self.actor.parameters()):
            o.data.copy_(n.data)
        soft_update(self.target_ref, self.ref, self._tau)

    def _next_v(self, obs_next: np.ndarray, value_type: str='rew') -> torch.Tensor:
        model = self.critic if value_type == 'rew' else self.cost_critic
        value = model(obs_next)
        return value

    def learn(self, batch: Batch, batch_size: Optional[int]=None, repeat: int=1) -> Dict[str, List[float]]:
        for field in ('obs', 'act', 'obs_next', 'rew', 'cost', 'return_r', 'return_c', 'ref_target'):
            assert_finite(f'{self.__class__.__name__}.learn.{field}', getattr(batch, field))
        with torch.no_grad():
            vs = self.critic(batch.obs)
            vs_next = self.critic(batch.obs_next)
            c_vs = self.cost_critic(batch.obs)
            c_vs_next = self.cost_critic(batch.obs_next)
            for (value_name, value) in (('vs', vs), ('vs_next', vs_next), ('c_vs', c_vs), ('c_vs_next', c_vs_next)):
                assert_finite(f'{self.__class__.__name__}.learn.{value_name}', value)
            if self._gae_lambda is None:
                adv = batch.return_r - vs
            else:
                # GAE stops across both true terminations and rollout truncations.
                adv = batch.rew + self._gamma * (1 - batch.terminate) * vs_next - vs
                for i in reversed(range(adv.shape[0])):
                    if not (batch.terminate[i, 0] or batch.trunc[i, 0] or i == adv.shape[0] - 1):
                        adv[i] += self._gamma * self._gae_lambda * adv[i + 1]
            assert_finite(f'{self.__class__.__name__}.learn.adv_raw', adv)
            adv_std = adv.std(unbiased=False).clamp_min(1e-08)
            assert_finite(f'{self.__class__.__name__}.learn.adv_std', adv_std)
            adv = ((adv - adv.mean()) / adv_std).detach()
            assert_finite(f'{self.__class__.__name__}.learn.adv', adv)
            batch.update(adv=adv)
            if self._gae_lambda is None:
                c_adv = batch.return_c - c_vs
            else:
                c_adv = batch.cost + self._gamma * (1 - batch.terminate) * c_vs_next - c_vs
                for i in reversed(range(c_adv.shape[0])):
                    if not (batch.terminate[i, 0] or batch.trunc[i, 0] or i == c_adv.shape[0] - 1):
                        c_adv[i] += self._gamma * self._gae_lambda * c_adv[i + 1]
            assert_finite(f'{self.__class__.__name__}.learn.c_adv_raw', c_adv)
            c_adv = ((c_adv - c_adv.mean()) / adv_std).detach()
            assert_finite(f'{self.__class__.__name__}.learn.c_adv', c_adv)
            batch.update(c_adv=c_adv)
        metrics = {}
        for _ in range(repeat):
            for b in batch.sampler(batch_size):
                met = self.train_ref(b)
                for (k, v) in met.items():
                    if f'loss/{k}' not in metrics:
                        metrics[f'loss/{k}'] = []
                    metrics[f'loss/{k}'].append(v)
                met = self.train_actor_critic(b)
                for (k, v) in met.items():
                    if f'loss/{k}' not in metrics:
                        metrics[f'loss/{k}'] = []
                    metrics[f'loss/{k}'].append(v)
        self.sync_weights()
        return metrics

    def train_ref(self, batch: Batch) -> Dict[str, float]:
        metrics = {}
        ref_prediction = self.ref(batch.obs, batch.act)
        assert_finite(f'{self.__class__.__name__}.train_ref.ref_prediction', ref_prediction)
        ref_loss = torch.nn.functional.mse_loss(ref_prediction, batch.ref_target)
        assert_finite(f'{self.__class__.__name__}.train_ref.ref_loss', ref_loss)
        metrics['ref_prediction_MSE'] = ref_loss.item()
        with torch.no_grad():
            pred_np = ref_prediction.cpu().numpy().reshape(-1)
            label_np = batch.ref_target.cpu().numpy().reshape(-1)
            if pred_np.size < 2 or np.std(pred_np) < 1e-12 or np.std(label_np) < 1e-12:
                corr = 0.0
            else:
                corr = np.corrcoef(pred_np, label_np)[0, 1]
                if not np.isfinite(corr):
                    corr = 0.0
            metrics['ref_prediction_corr'] = corr
        self.ref_optimizer.zero_grad()
        ref_loss.backward()
        ref_grad_norm = nn.utils.clip_grad_norm_(self.ref.parameters(), self._max_grad_norm)
        assert_finite(f'{self.__class__.__name__}.train_ref.grad_norm', ref_grad_norm)
        assert_module_finite(f'{self.__class__.__name__}.ref', self.ref, check_grad=True)
        self.ref_optimizer.step()
        assert_module_finite(f'{self.__class__.__name__}.ref', self.ref)
        return metrics

    def train_actor_critic(self, batch: Batch) -> Dict[str, float]:
        metrics = {}

        (actor_mu, actor_sigma) = self.actor(batch.obs)
        (old_actor_mu, old_actor_sigma) = self.actor_old(batch.obs)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.actor_mu', actor_mu)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.actor_sigma', actor_sigma)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.old_actor_mu', old_actor_mu)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.old_actor_sigma', old_actor_sigma)

        if torch.any(actor_sigma <= 0) or torch.any(old_actor_sigma <= 0):
            raise FloatingPointError(f'{self.__class__.__name__}.train_actor_critic sigma must be positive')
        dist = D.Independent(D.Normal(actor_mu, actor_sigma), 1)
        dist_old = D.Independent(D.Normal(old_actor_mu, old_actor_sigma), 1)
        act_normed = (batch.act - self._act_bias) / self._act_scale
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.act_normed', act_normed)
        log_prob_diff = dist.log_prob(act_normed) - dist_old.log_prob(act_normed)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.log_prob_diff_raw', log_prob_diff)
        log_prob_diff = torch.clamp(log_prob_diff, min=-15.0, max=15.0)
        ratio = torch.exp(log_prob_diff).unsqueeze(-1)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.ratio', ratio)
        vf_loss = F.mse_loss(self.critic(batch.obs), batch.return_r)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.vf_loss', vf_loss)
        self.critic_optim.zero_grad()
        vf_loss.backward()
        critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self._max_grad_norm)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.critic_grad_norm', critic_grad_norm)
        assert_module_finite(f'{self.__class__.__name__}.critic', self.critic, check_grad=True)
        self.critic_optim.step()

        assert_module_finite(f'{self.__class__.__name__}.critic', self.critic)
        metrics['r_critic_loss'] = vf_loss.item()
        c_vf_loss = F.mse_loss(self.cost_critic(batch.obs), batch.return_c)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.c_vf_loss', c_vf_loss)
        self.cost_critic_optim.zero_grad()
        c_vf_loss.backward()
        cost_critic_grad_norm = nn.utils.clip_grad_norm_(self.cost_critic.parameters(), self._max_grad_norm)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.cost_critic_grad_norm', cost_critic_grad_norm)
        assert_module_finite(f'{self.__class__.__name__}.cost_critic', self.cost_critic, check_grad=True)
        self.cost_critic_optim.step()
        assert_module_finite(f'{self.__class__.__name__}.cost_critic', self.cost_critic)
        metrics['c_critic_loss'] = c_vf_loss.item()
        rew_surr1 = ratio * batch.adv
        rew_surr2 = ratio.clamp(1.0 - self._clip_ratio_eps, 1.0 + self._clip_ratio_eps) * batch.adv
        rew_clip1 = torch.min(rew_surr1, rew_surr2)
        rew_clip2 = torch.max(rew_clip1, self._dual_clip_ratio * batch.adv)
        rew_surr = torch.where(batch.adv < 0, rew_clip2, rew_clip1).mean()
        cost_surr1 = ratio * batch.c_adv
        cost_surr2 = ratio.clamp(1.0 - self._clip_ratio_eps, 1.0 + self._clip_ratio_eps) * batch.c_adv
        cost_clip1 = torch.max(cost_surr1, cost_surr2)
        cost_clip2 = torch.min(cost_clip1, self._dual_clip_ratio * batch.c_adv)
        cost_surr = torch.where(batch.c_adv > 0, cost_clip2, cost_clip1).mean()
        entropy_loss = dist.entropy().mean()
        KL_loss = D.kl.kl_divergence(dist, dist_old).mean()
        self.lagrg = self.lagrg_updater.get_lagrg()

        
        # Optimize the dual-clipped reward surrogate under a cost penalty.
        actor_loss = -(rew_surr - self.lagrg * cost_surr) - self._entropy_coef * entropy_loss
        for (metric_name, metric_value) in (('rew_surr', rew_surr), ('cost_surr', cost_surr), ('entropy_loss', entropy_loss), ('KL_loss', KL_loss), ('actor_loss', actor_loss)):
            assert_finite(f'{self.__class__.__name__}.train_actor_critic.{metric_name}', metric_value)
        self.actor_optim.zero_grad()
        actor_loss.backward()
        actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self._max_grad_norm)
        assert_finite(f'{self.__class__.__name__}.train_actor_critic.actor_grad_norm', actor_grad_norm)
        assert_module_finite(f'{self.__class__.__name__}.actor', self.actor, check_grad=True)
        self.actor_optim.step()
        assert_module_finite(f'{self.__class__.__name__}.actor', self.actor)
        metrics.update({'kld': KL_loss.item(), 'entropy': entropy_loss.item(), 'r_adv': rew_surr.item(), 'c_adv': cost_surr.item()})
        return metrics

    def update_lagrangian_multiplier(self, Jc: float):
        assert_finite(f'{self.__class__.__name__}.update_lagrangian_multiplier.Jc', Jc)
        self.lagrg_updater.update(Jc, self.cost_limit)
        assert_finite(f'{self.__class__.__name__}.update_lagrangian_multiplier.lagrg', self.lagrg_updater.get_lagrg())
