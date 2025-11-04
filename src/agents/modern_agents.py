"""
Modern Reinforcement Learning Agents for Energy Management

This module provides implementations of state-of-the-art RL algorithms
optimized for energy management tasks, including PPO, SAC, TD3, and Rainbow DQN.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple, List
from abc import ABC, abstractmethod
import logging
import os

from stable_baselines3 import PPO, SAC, TD3, DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.utils import set_random_seed

logger = logging.getLogger(__name__)


class BaseRLAgent(ABC):
    """Abstract base class for RL agents"""
    
    def __init__(self, env, config: Dict[str, Any]):
        self.env = env
        self.config = config
        self.model = None
        
    @abstractmethod
    def train(self, total_timesteps: int, **kwargs) -> None:
        """Train the agent"""
        pass
    
    @abstractmethod
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Predict action for given observation"""
        pass
    
    def save(self, path: str) -> None:
        """Save the trained model"""
        if self.model is not None:
            self.model.save(path)
            logger.info(f"Model saved to {path}")
    
    def load(self, path: str) -> None:
        """Load a trained model"""
        if self.model is not None:
            self.model = self.model.load(path)
            logger.info(f"Model loaded from {path}")


class PPOPolicy(nn.Module):
    """Custom PPO policy for energy management"""
    
    def __init__(self, observation_space, action_space, lr_schedule=None):
        super().__init__()
        
        self.observation_space = observation_space
        self.action_space = action_space
        
        # Feature extraction
        self.features = nn.Sequential(
            nn.Linear(observation_space.shape[0], 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        
        # Actor (policy)
        self.actor_mean = nn.Linear(64, action_space.shape[0])
        self.actor_logstd = nn.Parameter(torch.zeros(action_space.shape[0]))
        
        # Critic (value function)
        self.critic = nn.Linear(64, 1)
        
    def forward(self, obs):
        features = self.features(obs)
        action_mean = self.actor_mean(features)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        
        return action_mean, action_std
    
    def get_value(self, obs):
        features = self.features(obs)
        return self.critic(features)


class EnergyPPOAgent(BaseRLAgent):
    """Proximal Policy Optimization agent for energy management"""
    
    def __init__(self, env, config: Dict[str, Any]):
        super().__init__(env, config)
        
        # Set up environment
        self.env = Monitor(env)
        self.vec_env = DummyVecEnv([lambda: self.env])
        
        # PPO configuration
        ppo_config = {
            "learning_rate": config.get("learning_rate", 3e-4),
            "n_steps": config.get("n_steps", 2048),
            "batch_size": config.get("batch_size", 64),
            "n_epochs": config.get("n_epochs", 10),
            "gamma": config.get("gamma", 0.99),
            "gae_lambda": config.get("gae_lambda", 0.95),
            "clip_range": config.get("clip_range", 0.2),
            "ent_coef": config.get("ent_coef", 0.0),
            "vf_coef": config.get("vf_coef", 0.5),
            "max_grad_norm": config.get("max_grad_norm", 0.5),
            "verbose": config.get("verbose", 1),
            "tensorboard_log": config.get("tensorboard_log", "./logs/ppo_tensorboard/"),
        }
        
        self.model = PPO("MlpPolicy", self.vec_env, **ppo_config)
        
        logger.info("Initialized PPO agent for energy management")
    
    def train(self, total_timesteps: int, **kwargs) -> None:
        """Train the PPO agent"""
        callback = kwargs.get("callback", None)
        self.model.learn(total_timesteps=total_timesteps, callback=callback)
        logger.info(f"PPO training completed for {total_timesteps} timesteps")
    
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Predict action using PPO policy"""
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action, _states


class EnergySACAgent(BaseRLAgent):
    """Soft Actor-Critic agent for energy management"""
    
    def __init__(self, env, config: Dict[str, Any]):
        super().__init__(env, config)
        
        # Set up environment
        self.env = Monitor(env)
        self.vec_env = DummyVecEnv([lambda: self.env])
        
        # SAC configuration
        sac_config = {
            "learning_rate": config.get("learning_rate", 3e-4),
            "buffer_size": config.get("buffer_size", 100000),
            "learning_starts": config.get("learning_starts", 1000),
            "batch_size": config.get("batch_size", 256),
            "tau": config.get("tau", 0.005),
            "gamma": config.get("gamma", 0.99),
            "train_freq": config.get("train_freq", 1),
            "gradient_steps": config.get("gradient_steps", 1),
            "ent_coef": config.get("ent_coef", "auto"),
            "target_update_interval": config.get("target_update_interval", 1),
            "target_entropy": config.get("target_entropy", "auto"),
            "verbose": config.get("verbose", 1),
            "tensorboard_log": config.get("tensorboard_log", "./logs/sac_tensorboard/"),
        }
        
        self.model = SAC("MlpPolicy", self.vec_env, **sac_config)
        
        logger.info("Initialized SAC agent for energy management")
    
    def train(self, total_timesteps: int, **kwargs) -> None:
        """Train the SAC agent"""
        callback = kwargs.get("callback", None)
        self.model.learn(total_timesteps=total_timesteps, callback=callback)
        logger.info(f"SAC training completed for {total_timesteps} timesteps")
    
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Predict action using SAC policy"""
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action, _states


class EnergyTD3Agent(BaseRLAgent):
    """Twin Delayed Deep Deterministic Policy Gradient agent"""
    
    def __init__(self, env, config: Dict[str, Any]):
        super().__init__(env, config)
        
        # Set up environment
        self.env = Monitor(env)
        self.vec_env = DummyVecEnv([lambda: self.env])
        
        # TD3 configuration
        td3_config = {
            "learning_rate": config.get("learning_rate", 3e-4),
            "buffer_size": config.get("buffer_size", 100000),
            "learning_starts": config.get("learning_starts", 1000),
            "batch_size": config.get("batch_size", 256),
            "tau": config.get("tau", 0.005),
            "gamma": config.get("gamma", 0.99),
            "train_freq": config.get("train_freq", 1),
            "gradient_steps": config.get("gradient_steps", 1),
            "policy_delay": config.get("policy_delay", 2),
            "target_policy_noise": config.get("target_policy_noise", 0.2),
            "target_noise_clip": config.get("target_noise_clip", 0.5),
            "verbose": config.get("verbose", 1),
            "tensorboard_log": config.get("tensorboard_log", "./logs/td3_tensorboard/"),
        }
        
        self.model = TD3("MlpPolicy", self.vec_env, **td3_config)
        
        logger.info("Initialized TD3 agent for energy management")
    
    def train(self, total_timesteps: int, **kwargs) -> None:
        """Train the TD3 agent"""
        callback = kwargs.get("callback", None)
        self.model.learn(total_timesteps=total_timesteps, callback=callback)
        logger.info(f"TD3 training completed for {total_timesteps} timesteps")
    
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Predict action using TD3 policy"""
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action, _states


class EnergyDQNAgent(BaseRLAgent):
    """Deep Q-Network agent for discrete action spaces"""
    
    def __init__(self, env, config: Dict[str, Any]):
        super().__init__(env, config)
        
        # Set up environment
        self.env = Monitor(env)
        self.vec_env = DummyVecEnv([lambda: self.env])
        
        # DQN configuration
        dqn_config = {
            "learning_rate": config.get("learning_rate", 1e-4),
            "buffer_size": config.get("buffer_size", 50000),
            "learning_starts": config.get("learning_starts", 1000),
            "batch_size": config.get("batch_size", 32),
            "tau": config.get("tau", 1.0),
            "gamma": config.get("gamma", 0.99),
            "train_freq": config.get("train_freq", 4),
            "gradient_steps": config.get("gradient_steps", 1),
            "target_update_interval": config.get("target_update_interval", 1000),
            "exploration_fraction": config.get("exploration_fraction", 0.1),
            "exploration_initial_eps": config.get("exploration_initial_eps", 1.0),
            "exploration_final_eps": config.get("exploration_final_eps", 0.05),
            "verbose": config.get("verbose", 1),
            "tensorboard_log": config.get("tensorboard_log", "./logs/dqn_tensorboard/"),
        }
        
        self.model = DQN("MlpPolicy", self.vec_env, **dqn_config)
        
        logger.info("Initialized DQN agent for energy management")
    
    def train(self, total_timesteps: int, **kwargs) -> None:
        """Train the DQN agent"""
        callback = kwargs.get("callback", None)
        self.model.learn(total_timesteps=total_timesteps, callback=callback)
        logger.info(f"DQN training completed for {total_timesteps} timesteps")
    
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Predict action using DQN policy"""
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action, _states


class TrainingCallback(BaseCallback):
    """Custom callback for training monitoring"""
    
    def __init__(self, check_freq: int, save_path: str, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = save_path
        self.best_mean_reward = -np.inf
    
    def _init_callback(self) -> None:
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
    
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Retrieve training reward
            x, y = ts2xy(load_results(self.save_path), 'timesteps')
            if len(x) > 0:
                # Mean training reward over the last 100 episodes
                mean_reward = np.mean(y[-100:])
                if self.verbose > 0:
                    print(f"Num timesteps: {self.num_timesteps}")
                    print(f"Best mean reward: {self.best_mean_reward:.2f} - Last mean reward per episode: {mean_reward:.2f}")
                
                # New best model, you could save the agent here
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    # Example for saving best model
                    if self.verbose > 0:
                        print(f"Saving new best model to {self.save_path}/best_model.zip")
                    self.model.save(f"{self.save_path}/best_model")
        
        return True


def create_agent(agent_type: str, env, config: Dict[str, Any]) -> BaseRLAgent:
    """
    Factory function to create RL agents
    
    Args:
        agent_type: Type of agent ('ppo', 'sac', 'td3', 'dqn')
        env: Environment instance
        config: Agent configuration
        
    Returns:
        Configured RL agent
    """
    agent_type = agent_type.lower()
    
    if agent_type == "ppo":
        return EnergyPPOAgent(env, config)
    elif agent_type == "sac":
        return EnergySACAgent(env, config)
    elif agent_type == "td3":
        return EnergyTD3Agent(env, config)
    elif agent_type == "dqn":
        return EnergyDQNAgent(env, config)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


if __name__ == "__main__":
    # Test agent creation
    from src.envs import make_energy_env
    
    env = make_energy_env()
    
    # Test PPO agent
    config = {"learning_rate": 3e-4, "verbose": 1}
    agent = create_agent("ppo", env, config)
    
    print("Testing PPO Agent")
    print("=" * 30)
    
    # Test prediction
    obs, _ = env.reset()
    action, _ = agent.predict(obs)
    print(f"Initial observation: {obs}")
    print(f"Predicted action: {action}")
    
    env.close()
