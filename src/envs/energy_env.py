"""
Energy Management Environment for Reinforcement Learning

This module implements a gymnasium-compatible environment for energy management
in smart grids and buildings. The agent learns to optimize battery charging/discharging
decisions based on time-of-use pricing and energy demand patterns.
"""

import gymnasium as gym
import numpy as np
from typing import Tuple, Dict, Any, Optional
from gymnasium import spaces
import logging

logger = logging.getLogger(__name__)


class EnergyManagementEnv(gym.Env):
    """
    Energy Management Environment
    
    A gymnasium-compatible environment simulating a home energy system with:
    - Battery storage with configurable capacity
    - Time-of-use electricity pricing
    - Variable energy demand patterns
    - 24-hour simulation periods
    
    The agent's goal is to minimize total energy costs by optimizing when to
    charge, discharge, or maintain the battery.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        battery_capacity: float = 10.0,
        max_action: float = 1.0,
        initial_battery: float = 5.0,
        hours: int = 24,
        price_base: float = 0.1,
        price_peak_multiplier: float = 3.0,
        peak_hours: Tuple[int, int] = (18, 22),
        demand_base: float = 1.0,
        demand_peak: float = 2.0,
        render_mode: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize the Energy Management Environment
        
        Args:
            battery_capacity: Maximum battery capacity (kWh)
            max_action: Maximum charge/discharge rate per hour (kWh)
            initial_battery: Initial battery level (kWh)
            hours: Number of hours in simulation period
            price_base: Base electricity price ($/kWh)
            price_peak_multiplier: Peak price multiplier
            peak_hours: Tuple of (start, end) peak hours
            demand_base: Base energy demand (kWh)
            demand_peak: Peak energy demand (kWh)
            render_mode: Rendering mode ('human' or 'rgb_array')
        """
        super().__init__()
        
        # Environment parameters
        self.battery_capacity = battery_capacity
        self.max_action = max_action
        self.initial_battery = initial_battery
        self.hours = hours
        self.price_base = price_base
        self.price_peak_multiplier = price_peak_multiplier
        self.peak_hours = peak_hours
        self.demand_base = demand_base
        self.demand_peak = demand_peak
        self.render_mode = render_mode
        
        # State space: (time, battery_level)
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0]),
            high=np.array([float(hours), battery_capacity]),
            dtype=np.float32
        )
        
        # Action space: continuous charging/discharging rate
        self.action_space = spaces.Box(
            low=-max_action,
            high=max_action,
            shape=(1,),
            dtype=np.float32
        )
        
        # Initialize state
        self.reset()
        
        logger.info(f"Initialized EnergyManagementEnv with capacity={battery_capacity}, "
                   f"max_action={max_action}, hours={hours}")
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state
        
        Args:
            seed: Random seed for reproducibility
            options: Additional options for reset
            
        Returns:
            Initial observation and info dict
        """
        super().reset(seed=seed)
        
        self.time = 0
        self.battery = self.initial_battery
        self.total_cost = 0.0
        self.total_demand = 0.0
        self.total_supply = 0.0
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment
        
        Args:
            action: Charging/discharging action [-max_action, max_action]
            
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Clip action to valid range
        action = np.clip(action, -self.max_action, self.max_action)[0]
        
        # Get current pricing and demand
        price = self._get_price(self.time)
        demand = self._get_demand(self.time)
        
        # Update battery level
        old_battery = self.battery
        self.battery = np.clip(self.battery + action, 0.0, self.battery_capacity)
        
        # Calculate energy flows
        supply = max(action, 0)  # Energy supplied to grid
        grid_use = max(demand - supply, 0)  # Energy from grid
        
        # Calculate cost
        cost = grid_use * price
        self.total_cost += cost
        self.total_demand += demand
        self.total_supply += supply
        
        # Calculate reward (negative cost with efficiency bonus)
        reward = -cost
        
        # Add efficiency bonus for optimal battery usage
        battery_efficiency = 1.0 - abs(self.battery - self.battery_capacity / 2) / (self.battery_capacity / 2)
        reward += 0.1 * battery_efficiency
        
        # Update time
        self.time += 1
        
        # Check termination conditions
        terminated = self.time >= self.hours
        truncated = False
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation"""
        return np.array([float(self.time), self.battery], dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Get current info dictionary"""
        return {
            "time": self.time,
            "battery_level": self.battery,
            "battery_percentage": self.battery / self.battery_capacity,
            "total_cost": self.total_cost,
            "total_demand": self.total_demand,
            "total_supply": self.total_supply,
            "current_price": self._get_price(self.time),
            "current_demand": self._get_demand(self.time),
        }
    
    def _get_price(self, hour: int) -> float:
        """
        Get electricity price for given hour
        
        Args:
            hour: Hour of day (0-23)
            
        Returns:
            Price per kWh
        """
        if self.peak_hours[0] <= hour <= self.peak_hours[1]:
            return self.price_base * self.price_peak_multiplier
        return self.price_base
    
    def _get_demand(self, hour: int) -> float:
        """
        Get energy demand for given hour
        
        Args:
            hour: Hour of day (0-23)
            
        Returns:
            Energy demand in kWh
        """
        if self.peak_hours[0] <= hour <= self.peak_hours[1]:
            return self.demand_peak
        return self.demand_base
    
    def render(self):
        """Render the environment"""
        if self.render_mode == "human":
            print(f"Time: {self.time:2d}h | Battery: {self.battery:5.2f}kWh "
                  f"({self.battery/self.battery_capacity*100:4.1f}%) | "
                  f"Price: ${self._get_price(self.time):.3f}/kWh | "
                  f"Demand: {self._get_demand(self.time):.1f}kWh | "
                  f"Total Cost: ${self.total_cost:.2f}")
        elif self.render_mode == "rgb_array":
            # For future implementation of visual rendering
            pass
    
    def close(self):
        """Close the environment"""
        pass


# Convenience function to create environment
def make_energy_env(**kwargs) -> EnergyManagementEnv:
    """
    Create an EnergyManagementEnv instance with default parameters
    
    Args:
        **kwargs: Environment parameters to override defaults
        
    Returns:
        Configured EnergyManagementEnv instance
    """
    return EnergyManagementEnv(**kwargs)


if __name__ == "__main__":
    # Test the environment
    env = make_energy_env(render_mode="human")
    
    print("Testing Energy Management Environment")
    print("=" * 50)
    
    obs, info = env.reset()
    print(f"Initial state: {obs}")
    print(f"Initial info: {info}")
    print()
    
    for step in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        env.render()
        print(f"Action: {action[0]:.2f} | Reward: {reward:.3f}")
        
        if terminated or truncated:
            break
        print()
    
    env.close()
