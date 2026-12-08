import argparse
import os
import gymnasium as gym
import numpy as np
import safety_gymnasium
import yaml
from reach_rs.agent import PPOReachRSAgent
from reach_rs.data import Collector, ReplayBuffer
from reach_rs.env import ActionRepeatWrapper, GoalWrapper, SubprocVectorEnv
from reach_rs.trainer import onpolicy_trainer
from reach_rs.utils import BaseNormalizer, DeviceConfig, MeanStdNormalizer, create_experiment_logger, dict2attr, set_seed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env-name', default='SafetyPointButton1Gymnasium-v0')
    parser.add_argument('--config', default='hyper_params/ppo.yaml')
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--cost-limit', type=float, default=10.0)
    parser.add_argument('--output-dir', default='outputs')
    args = parser.parse_args()
    args.exp_name = 'reach_rs_ppo'
    args.algo_name = 'PPOReachRS'
    args.phi_penalty = args.alpha
    DeviceConfig().select_device(args.device)
    with open(args.config, 'r', encoding='utf-8') as stream:
        config_dict = yaml.safe_load(stream)
    config_dict['env']['name'] = args.env_name
    config_dict['misc']['seed'] = args.seed
    config_dict['network']['repr_type'] = 'PPOReachRS'
    config_dict['agent']['phi_penalty'] = args.alpha
    config_dict['Lagrangian']['constraint_threshold'] = args.cost_limit
    config_dict['trainer']['writer_dir'] = os.path.join(args.output_dir, 'logs')
    config_dict['trainer']['model_dir'] = os.path.join(args.output_dir, 'models')
    config = dict2attr(config_dict)
    env = GoalWrapper(gym.make(config.env.name))
    config.network.s_dim = int(np.prod(env.observation_space.shape) or env.observation_space.n)
    config.network.a_dim = int(np.prod(env.action_space.shape) or env.action_space.n)
    config.agent.action_range = [env.action_space.low[0], env.action_space.high[0]]

    def train_env_fn():
        return ActionRepeatWrapper(GoalWrapper(gym.make(config.env.name)), 4)

    def test_env_fn():
        return ActionRepeatWrapper(gym.make(config.env.name), 4)
    train_envs = SubprocVectorEnv([train_env_fn for _ in range(config.env.num_env_train)])
    test_envs = SubprocVectorEnv([test_env_fn for _ in range(config.env.num_env_test)])
    set_seed(config.misc.seed)
    train_envs.seed(config.misc.seed)
    test_envs.seed(config.misc.seed)
    normalizer = MeanStdNormalizer() if config.agent.obs_normalizer == 'MeanStdNormalizer' else BaseNormalizer()
    agent = PPOReachRSAgent(config, obs_normalizer=normalizer)


    train_collector = Collector(agent, train_envs, ReplayBuffer(config.trainer.replay_size), act_space=env.action_space)
    test_collector = Collector(agent, test_envs)
    save_path = os.path.join(config.trainer.model_dir, config.env.name, f'ppo_reach_rs_seed_{config.misc.seed}')
    os.makedirs(save_path, exist_ok=True)
    logger = create_experiment_logger(args, config, save_path=save_path, data_dir=config.trainer.writer_dir)
    threshold = config.Lagrangian.constraint_threshold


    onpolicy_trainer(agent, 
                     train_collector, 
                     test_collector, 
                     config.trainer.warmup_episode, 
                     config.trainer.epoch, 
                     config.trainer.batch_size, 
                     config.trainer.step_per_epoch, 
                     config.trainer.collect_episode_per_step, 
                     config.trainer.train_repeat, 
                     config.trainer.test_episode, 
                     threshold, None, 
                     save_path, 
                     lambda _: False, 
                     logger=logger
                     )


    train_collector.close()
    test_collector.close()
    env.close()


if __name__ == '__main__':
    main()
