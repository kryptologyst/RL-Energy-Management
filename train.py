#!/usr/bin/env python3
"""
Main training script for RL Energy Management

This script provides a comprehensive training pipeline for energy management
using various state-of-the-art reinforcement learning algorithms.
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import wandb
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs import make_energy_env
from src.agents import create_agent, TrainingCallback
from src.utils import load_config, setup_logging, ensure_dir
from src.utils.visualization import EnergyVisualizer, create_training_summary


def parse_args() -> argparse.Namespace:
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train RL agents for energy management")
    
    parser.add_argument(
        "--agent", 
        type=str, 
        default="ppo",
        choices=["ppo", "sac", "td3", "dqn"],
        help="RL algorithm to use"
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/default.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--timesteps", 
        type=int, 
        default=None,
        help="Number of training timesteps (overrides config)"
    )
    
    parser.add_argument(
        "--seed", 
        type=int, 
        default=None,
        help="Random seed (overrides config)"
    )
    
    parser.add_argument(
        "--eval", 
        action="store_true",
        help="Run evaluation after training"
    )
    
    parser.add_argument(
        "--render", 
        action="store_true",
        help="Render environment during evaluation"
    )
    
    parser.add_argument(
        "--save-model", 
        action="store_true",
        help="Save trained model"
    )
    
    parser.add_argument(
        "--wandb", 
        action="store_true",
        help="Use Weights & Biases logging"
    )
    
    parser.add_argument(
        "--tensorboard", 
        action="store_true",
        help="Use TensorBoard logging"
    )
    
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="results",
        help="Output directory for results"
    )
    
    return parser.parse_args()


def setup_wandb(config: Dict[str, Any], agent_type: str) -> None:
    """Setup Weights & Biases logging"""
    wandb.init(
        project=config["logging"]["wandb_project"],
        entity=config["logging"]["wandb_entity"],
        name=f"{agent_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        config=config
    )


def train_agent(
    agent_type: str,
    config: Dict[str, Any],
    args: argparse.Namespace
) -> Dict[str, Any]:
    """
    Train an RL agent for energy management
    
    Args:
        agent_type: Type of RL agent
        config: Configuration dictionary
        args: Command line arguments
        
    Returns:
        Training results dictionary
    """
    logger = logging.getLogger(__name__)
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    ensure_dir(str(output_dir))
    
    # Create environment
    env_config = config["environment"]
    env = make_energy_env(**env_config)
    
    # Setup agent configuration
    agent_config = config["agents"][agent_type].copy()
    
    # Override with command line arguments
    if args.timesteps:
        config["training"]["total_timesteps"] = args.timesteps
    if args.seed:
        config["training"]["seed"] = args.seed
    
    # Add logging configuration
    if args.tensorboard:
        agent_config["tensorboard_log"] = str(output_dir / "tensorboard")
    
    # Create agent
    logger.info(f"Creating {agent_type.upper()} agent...")
    agent = create_agent(agent_type, env, agent_config)
    
    # Setup callbacks
    callbacks = []
    if args.save_model:
        callback = TrainingCallback(
            check_freq=config["training"]["eval_freq"],
            save_path=str(output_dir / "models"),
            verbose=1
        )
        callbacks.append(callback)
    
    # Train agent
    logger.info(f"Starting training for {config['training']['total_timesteps']} timesteps...")
    
    if args.wandb:
        setup_wandb(config, agent_type)
    
    agent.train(
        total_timesteps=config["training"]["total_timesteps"],
        callback=callbacks[0] if callbacks else None
    )
    
    # Save final model
    if args.save_model:
        model_path = output_dir / "models" / f"{agent_type}_final"
        agent.save(str(model_path))
        logger.info(f"Final model saved to {model_path}")
    
    # Close environment
    env.close()
    
    return {
        "agent_type": agent_type,
        "config": config,
        "agent": agent
    }


def evaluate_agent(
    agent,
    config: Dict[str, Any],
    args: argparse.Namespace,
    n_episodes: int = 10
) -> Dict[str, Any]:
    """
    Evaluate trained agent
    
    Args:
        agent: Trained RL agent
        config: Configuration dictionary
        args: Command line arguments
        n_episodes: Number of episodes to evaluate
        
    Returns:
        Evaluation results dictionary
    """
    logger = logging.getLogger(__name__)
    
    # Create evaluation environment
    env_config = config["environment"].copy()
    env_config["render_mode"] = "human" if args.render else None
    env = make_energy_env(**env_config)
    
    episode_rewards = []
    episode_costs = []
    episode_data = []
    
    logger.info(f"Evaluating agent for {n_episodes} episodes...")
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_cost = 0
        
        battery_levels = []
        prices = []
        demands = []
        actions = []
        
        done = False
        while not done:
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_cost += info.get("total_cost", 0)
            
            battery_levels.append(info["battery_level"])
            prices.append(info["current_price"])
            demands.append(info["current_demand"])
            actions.append(action[0])
            
            done = terminated or truncated
            
            if args.render:
                env.render()
        
        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        episode_data.append({
            "battery_levels": battery_levels,
            "prices": prices,
            "demands": demands,
            "actions": actions
        })
        
        logger.info(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Cost = {episode_cost:.2f}")
    
    env.close()
    
    # Calculate statistics
    results = {
        "episode_rewards": episode_rewards,
        "episode_costs": episode_costs,
        "mean_reward": np.mean(episode_rewards),
        "std_reward": np.std(episode_rewards),
        "mean_cost": np.mean(episode_costs),
        "std_cost": np.std(episode_costs),
        "episode_data": episode_data
    }
    
    logger.info(f"Evaluation Results:")
    logger.info(f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    logger.info(f"  Mean Cost: {results['mean_cost']:.2f} ± {results['std_cost']:.2f}")
    
    return results


def main():
    """Main training function"""
    args = parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup logging
    log_config = config["logging"]
    setup_logging(
        log_level=log_config["level"],
        log_file=log_config.get("log_file")
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting RL Energy Management training with {args.agent.upper()}")
    logger.info(f"Configuration: {args.config}")
    
    try:
        # Train agent
        training_results = train_agent(args.agent, config, args)
        
        # Evaluate agent if requested
        if args.eval:
            logger.info("Starting evaluation...")
            eval_results = evaluate_agent(
                training_results["agent"],
                config,
                args,
                n_episodes=10
            )
            
            # Create visualizations
            visualizer = EnergyVisualizer()
            
            # Plot training curves (if available)
            if "rewards" in training_results:
                visualizer.plot_training_curves(
                    training_results["rewards"],
                    training_results.get("costs"),
                    save_path=f"{args.output_dir}/training_curves.png"
                )
            
            # Plot evaluation results
            if eval_results["episode_data"]:
                # Use first episode data for visualization
                episode_data = eval_results["episode_data"][0]
                visualizer.plot_energy_profile(
                    episode_data["battery_levels"],
                    episode_data["prices"],
                    episode_data["demands"],
                    episode_data["actions"],
                    save_path=f"{args.output_dir}/energy_profile.png"
                )
            
            # Create training summary
            summary = create_training_summary(
                eval_results["episode_rewards"],
                eval_results["episode_costs"],
                config
            )
            
            # Save results
            import json
            with open(f"{args.output_dir}/results.json", "w") as f:
                json.dump({
                    "training_results": training_results,
                    "evaluation_results": eval_results,
                    "summary": summary
                }, f, indent=2)
            
            logger.info(f"Results saved to {args.output_dir}")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise
    
    finally:
        if args.wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
