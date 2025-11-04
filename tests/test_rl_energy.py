"""
Unit tests for RL Energy Management project
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.envs import EnergyManagementEnv, make_energy_env
from src.agents import create_agent, EnergyPPOAgent, EnergySACAgent
from src.utils import load_config, save_config


class TestEnergyEnvironment:
    """Test cases for EnergyManagementEnv"""
    
    def test_env_initialization(self):
        """Test environment initialization"""
        env = EnergyManagementEnv()
        
        assert env.battery_capacity == 10.0
        assert env.max_action == 1.0
        assert env.hours == 24
        assert env.observation_space.shape == (2,)
        assert env.action_space.shape == (1,)
    
    def test_env_reset(self):
        """Test environment reset"""
        env = EnergyManagementEnv()
        obs, info = env.reset()
        
        assert len(obs) == 2
        assert obs[0] == 0  # time
        assert obs[1] == 5.0  # initial battery
        assert info["time"] == 0
        assert info["battery_level"] == 5.0
    
    def test_env_step(self):
        """Test environment step"""
        env = EnergyManagementEnv()
        obs, info = env.reset()
        
        action = np.array([0.5])  # charge battery
        obs, reward, terminated, truncated, info = env.step(action)
        
        assert len(obs) == 2
        assert obs[1] == 5.5  # battery increased by 0.5
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)
    
    def test_env_termination(self):
        """Test environment termination"""
        env = EnergyManagementEnv(hours=2)  # Short episode for testing
        obs, info = env.reset()
        
        done = False
        steps = 0
        while not done and steps < 10:
            action = np.array([0.0])  # no action
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        assert terminated
        assert info["time"] == 2
    
    def test_price_calculation(self):
        """Test electricity price calculation"""
        env = EnergyManagementEnv()
        
        # Test base price
        base_price = env._get_price(10)  # 10 AM
        assert base_price == 0.1
        
        # Test peak price
        peak_price = env._get_price(20)  # 8 PM
        assert peak_price == 0.3
    
    def test_demand_calculation(self):
        """Test energy demand calculation"""
        env = EnergyManagementEnv()
        
        # Test base demand
        base_demand = env._get_demand(10)  # 10 AM
        assert base_demand == 1.0
        
        # Test peak demand
        peak_demand = env._get_demand(20)  # 8 PM
        assert peak_demand == 2.0
    
    def test_battery_constraints(self):
        """Test battery capacity constraints"""
        env = EnergyManagementEnv(battery_capacity=5.0)
        obs, info = env.reset()
        
        # Test overcharge protection
        action = np.array([10.0])  # Try to charge more than capacity
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs[1] == 5.0  # Should be capped at capacity
        
        # Test undercharge protection
        action = np.array([-10.0])  # Try to discharge more than available
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs[1] == 0.0  # Should be capped at 0


class TestRLAgents:
    """Test cases for RL agents"""
    
    def test_agent_creation(self):
        """Test agent creation"""
        env = make_energy_env()
        
        # Test PPO agent creation
        ppo_agent = create_agent("ppo", env, {"learning_rate": 3e-4})
        assert isinstance(ppo_agent, EnergyPPOAgent)
        
        # Test SAC agent creation
        sac_agent = create_agent("sac", env, {"learning_rate": 3e-4})
        assert isinstance(sac_agent, EnergySACAgent)
        
        env.close()
    
    def test_agent_prediction(self):
        """Test agent prediction"""
        env = make_energy_env()
        agent = create_agent("ppo", env, {"learning_rate": 3e-4})
        
        obs, info = env.reset()
        action, _ = agent.predict(obs)
        
        assert len(action) == 1
        assert isinstance(action[0], float)
        
        env.close()
    
    def test_invalid_agent_type(self):
        """Test invalid agent type raises error"""
        env = make_energy_env()
        
        with pytest.raises(ValueError):
            create_agent("invalid", env, {})
        
        env.close()


class TestUtilities:
    """Test cases for utility functions"""
    
    def test_config_loading(self):
        """Test configuration loading"""
        # Create a temporary config file
        import tempfile
        import json
        
        config_data = {
            "environment": {
                "battery_capacity": 10.0,
                "max_action": 1.0
            },
            "training": {
                "total_timesteps": 10000
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            loaded_config = load_config(temp_path)
            assert loaded_config == config_data
        finally:
            Path(temp_path).unlink()
    
    def test_config_saving(self):
        """Test configuration saving"""
        import tempfile
        
        config_data = {
            "test": "data",
            "number": 42
        }
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            save_config(config_data, temp_path)
            loaded_config = load_config(temp_path)
            assert loaded_config == config_data
        finally:
            Path(temp_path).unlink()


class TestIntegration:
    """Integration tests"""
    
    def test_full_training_cycle(self):
        """Test a complete training cycle"""
        env = make_energy_env(hours=2)  # Short episode for testing
        agent = create_agent("ppo", env, {
            "learning_rate": 3e-4,
            "n_steps": 64,  # Small for testing
            "batch_size": 32,
            "n_epochs": 2
        })
        
        # Train for a few steps
        agent.train(total_timesteps=128)
        
        # Test prediction after training
        obs, info = env.reset()
        action, _ = agent.predict(obs)
        
        assert len(action) == 1
        assert isinstance(action[0], float)
        
        env.close()
    
    def test_evaluation_cycle(self):
        """Test evaluation cycle"""
        env = make_energy_env(hours=2)
        agent = create_agent("ppo", env, {
            "learning_rate": 3e-4,
            "n_steps": 64,
            "batch_size": 32,
            "n_epochs": 2
        })
        
        # Train briefly
        agent.train(total_timesteps=128)
        
        # Evaluate
        episode_rewards = []
        for _ in range(3):  # 3 episodes
            obs, info = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                action, _ = agent.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
        
        assert len(episode_rewards) == 3
        assert all(isinstance(r, float) for r in episode_rewards)
        
        env.close()


if __name__ == "__main__":
    pytest.main([__file__])
