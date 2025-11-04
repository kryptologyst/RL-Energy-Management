"""
Visualization utilities for RL Energy Management
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px


class EnergyVisualizer:
    """Visualization class for energy management RL results"""
    
    def __init__(self, style: str = "seaborn-v0_8"):
        """
        Initialize visualizer
        
        Args:
            style: Matplotlib style to use
        """
        plt.style.use(style)
        sns.set_palette("husl")
        
    def plot_training_curves(
        self,
        rewards: List[float],
        costs: Optional[List[float]] = None,
        window_size: int = 100,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot training curves for rewards and costs
        
        Args:
            rewards: List of episode rewards
            costs: Optional list of episode costs
            window_size: Window size for moving average
            save_path: Optional path to save plot
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot rewards
        episodes = range(len(rewards))
        smoothed_rewards = self._moving_average(rewards, window_size)
        
        axes[0].plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
        axes[0].plot(episodes[window_size-1:], smoothed_rewards, color='blue', linewidth=2, label=f'Moving Avg ({window_size})')
        axes[0].set_title('Training Rewards Over Time')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Total Reward')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot costs if provided
        if costs is not None:
            smoothed_costs = self._moving_average(costs, window_size)
            axes[1].plot(episodes, costs, alpha=0.3, color='red', label='Raw')
            axes[1].plot(episodes[window_size-1:], smoothed_costs, color='red', linewidth=2, label=f'Moving Avg ({window_size})')
            axes[1].set_title('Training Costs Over Time')
            axes[1].set_xlabel('Episode')
            axes[1].set_ylabel('Total Cost')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_energy_profile(
        self,
        battery_levels: List[float],
        prices: List[float],
        demands: List[float],
        actions: List[float],
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot energy profile over time
        
        Args:
            battery_levels: Battery levels over time
            prices: Electricity prices over time
            demands: Energy demands over time
            actions: Actions taken over time
            save_path: Optional path to save plot
        """
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))
        hours = range(len(battery_levels))
        
        # Battery levels
        axes[0].plot(hours, battery_levels, 'b-', linewidth=2, label='Battery Level')
        axes[0].set_title('Battery Level Over Time')
        axes[0].set_ylabel('Battery Level (kWh)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Electricity prices
        axes[1].plot(hours, prices, 'r-', linewidth=2, label='Price')
        axes[1].set_title('Electricity Prices Over Time')
        axes[1].set_ylabel('Price ($/kWh)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Energy demands
        axes[2].plot(hours, demands, 'g-', linewidth=2, label='Demand')
        axes[2].set_title('Energy Demands Over Time')
        axes[2].set_ylabel('Demand (kWh)')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        # Actions
        axes[3].plot(hours, actions, 'm-', linewidth=2, label='Action')
        axes[3].set_title('Actions Over Time')
        axes[3].set_xlabel('Hour')
        axes[3].set_ylabel('Action (kWh)')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_agent_comparison(
        self,
        results: Dict[str, List[float]],
        window_size: int = 100,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot comparison of different agents
        
        Args:
            results: Dictionary mapping agent names to reward lists
            window_size: Window size for moving average
            save_path: Optional path to save plot
        """
        plt.figure(figsize=(12, 6))
        
        for agent_name, rewards in results.items():
            episodes = range(len(rewards))
            smoothed_rewards = self._moving_average(rewards, window_size)
            
            plt.plot(episodes, rewards, alpha=0.3)
            plt.plot(episodes[window_size-1:], smoothed_rewards, linewidth=2, label=agent_name)
        
        plt.title('Agent Performance Comparison')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_interactive_dashboard(
        self,
        data: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> None:
        """
        Create interactive dashboard using Plotly
        
        Args:
            data: Dictionary containing training data
            save_path: Optional path to save HTML file
        """
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Training Rewards', 'Battery Levels', 'Price Profile', 'Action Distribution'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Training rewards
        if 'rewards' in data:
            episodes = list(range(len(data['rewards'])))
            fig.add_trace(
                go.Scatter(x=episodes, y=data['rewards'], mode='lines', name='Rewards'),
                row=1, col=1
            )
        
        # Battery levels
        if 'battery_levels' in data:
            hours = list(range(len(data['battery_levels'])))
            fig.add_trace(
                go.Scatter(x=hours, y=data['battery_levels'], mode='lines', name='Battery'),
                row=1, col=2
            )
        
        # Price profile
        if 'prices' in data:
            hours = list(range(len(data['prices'])))
            fig.add_trace(
                go.Scatter(x=hours, y=data['prices'], mode='lines', name='Prices'),
                row=2, col=1
            )
        
        # Action distribution
        if 'actions' in data:
            fig.add_trace(
                go.Histogram(x=data['actions'], name='Actions'),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=True, title_text="Energy Management RL Dashboard")
        
        if save_path:
            fig.write_html(save_path)
        
        fig.show()
    
    def _moving_average(self, data: List[float], window_size: int) -> List[float]:
        """Calculate moving average"""
        if len(data) < window_size:
            return data
        
        moving_avg = []
        for i in range(window_size - 1, len(data)):
            window = data[i - window_size + 1:i + 1]
            moving_avg.append(sum(window) / len(window))
        
        return moving_avg


def create_training_summary(
    rewards: List[float],
    costs: List[float],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Create training summary statistics
    
    Args:
        rewards: List of episode rewards
        costs: List of episode costs
        config: Training configuration
        
    Returns:
        Summary statistics dictionary
    """
    summary = {
        "total_episodes": len(rewards),
        "final_reward": rewards[-1] if rewards else 0,
        "best_reward": max(rewards) if rewards else 0,
        "avg_reward": np.mean(rewards) if rewards else 0,
        "final_cost": costs[-1] if costs else 0,
        "best_cost": min(costs) if costs else 0,
        "avg_cost": np.mean(costs) if costs else 0,
        "config": config
    }
    
    return summary


if __name__ == "__main__":
    # Test visualization
    visualizer = EnergyVisualizer()
    
    # Generate sample data
    episodes = 1000
    rewards = np.random.normal(-2, 1, episodes).cumsum()
    costs = np.random.normal(2, 0.5, episodes).cumsum()
    
    # Test plotting functions
    visualizer.plot_training_curves(rewards, costs)
    
    # Test interactive dashboard
    data = {
        'rewards': rewards.tolist(),
        'battery_levels': np.random.uniform(0, 10, 24).tolist(),
        'prices': np.random.uniform(0.1, 0.4, 24).tolist(),
        'actions': np.random.uniform(-1, 1, 24).tolist()
    }
    
    visualizer.plot_interactive_dashboard(data)
