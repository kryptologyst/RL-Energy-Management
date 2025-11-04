#!/usr/bin/env python3
"""
Modern RL Energy Management - Main Demo Script

This script demonstrates the modernized reinforcement learning system
for energy management with state-of-the-art algorithms and interfaces.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs import make_energy_env
from src.agents import create_agent
from src.utils import setup_logging
from src.utils.visualization import EnergyVisualizer


def main():
    """Main demonstration function"""
    
    # Setup logging
    setup_logging(log_level="INFO")
    logger = logging.getLogger(__name__)
    
    print("🚀 RL Energy Management - Modern Demo")
    print("=" * 50)
    
    # Create environment
    logger.info("Creating energy management environment...")
    env = make_energy_env(
        battery_capacity=10.0,
        max_action=1.0,
        initial_battery=5.0,
        render_mode="human"
    )
    
    print(f"✅ Environment created:")
    print(f"   - Battery capacity: {env.battery_capacity} kWh")
    print(f"   - Max action: {env.max_action} kWh")
    print(f"   - Observation space: {env.observation_space}")
    print(f"   - Action space: {env.action_space}")
    
    # Test random policy
    logger.info("Testing random policy...")
    obs, info = env.reset()
    random_reward = 0
    random_data = {"battery_levels": [], "prices": [], "demands": [], "actions": []}
    
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        random_reward += reward
        random_data["battery_levels"].append(info["battery_level"])
        random_data["prices"].append(info["current_price"])
        random_data["demands"].append(info["current_demand"])
        random_data["actions"].append(action[0])
        
        done = terminated or truncated
    
    print(f"📊 Random policy results:")
    print(f"   - Total reward: {random_reward:.2f}")
    print(f"   - Total cost: ${info['total_cost']:.2f}")
    
    # Train PPO agent
    logger.info("Training PPO agent...")
    agent = create_agent("ppo", env, {
        "learning_rate": 3e-4,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "verbose": 1
    })
    
    print("🤖 Training PPO agent (this may take a few minutes)...")
    agent.train(total_timesteps=50000)
    print("✅ Training completed!")
    
    # Evaluate trained agent
    logger.info("Evaluating trained agent...")
    obs, info = env.reset()
    ppo_reward = 0
    ppo_data = {"battery_levels": [], "prices": [], "demands": [], "actions": []}
    
    done = False
    while not done:
        action, _ = agent.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        ppo_reward += reward
        ppo_data["battery_levels"].append(info["battery_level"])
        ppo_data["prices"].append(info["current_price"])
        ppo_data["demands"].append(info["current_demand"])
        ppo_data["actions"].append(action[0])
        
        done = terminated or truncated
    
    print(f"📈 PPO agent results:")
    print(f"   - Total reward: {ppo_reward:.2f}")
    print(f"   - Total cost: ${info['total_cost']:.2f}")
    
    # Calculate improvement
    improvement = ((ppo_reward - random_reward) / abs(random_reward)) * 100
    print(f"🎯 Improvement: {improvement:.1f}%")
    
    # Create visualizations
    logger.info("Creating visualizations...")
    visualizer = EnergyVisualizer()
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    hours = range(24)
    
    # Battery levels
    axes[0, 0].plot(hours, random_data["battery_levels"], 'b-', label='Random', linewidth=2)
    axes[0, 0].plot(hours, ppo_data["battery_levels"], 'r-', label='PPO', linewidth=2)
    axes[0, 0].set_title('Battery Levels Over Time')
    axes[0, 0].set_ylabel('Battery Level (kWh)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Actions
    axes[0, 1].plot(hours, random_data["actions"], 'b-', label='Random', linewidth=2)
    axes[0, 1].plot(hours, ppo_data["actions"], 'r-', label='PPO', linewidth=2)
    axes[0, 1].set_title('Actions Over Time')
    axes[0, 1].set_ylabel('Action (kWh)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Prices
    axes[1, 0].plot(hours, random_data["prices"], 'g-', label='Price', linewidth=2)
    axes[1, 0].set_title('Electricity Prices')
    axes[1, 0].set_xlabel('Hour')
    axes[1, 0].set_ylabel('Price ($/kWh)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Demands
    axes[1, 1].plot(hours, random_data["demands"], 'm-', label='Demand', linewidth=2)
    axes[1, 1].set_title('Energy Demands')
    axes[1, 1].set_xlabel('Hour')
    axes[1, 1].set_ylabel('Demand (kWh)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.suptitle('Random vs PPO Agent Comparison', fontsize=16, y=1.02)
    plt.savefig('results/comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save model
    logger.info("Saving trained model...")
    model_path = "models/ppo_energy_demo"
    agent.save(model_path)
    print(f"💾 Model saved to: {model_path}")
    
    # Close environment
    env.close()
    
    print("\n🎉 Demo completed successfully!")
    print("\nNext steps:")
    print("1. Run 'streamlit run app.py' for interactive web interface")
    print("2. Run 'python train.py --agent sac --timesteps 100000' for SAC training")
    print("3. Check 'notebooks/demo.ipynb' for detailed analysis")
    print("4. Run 'pytest tests/' to execute test suite")


if __name__ == "__main__":
    main()
