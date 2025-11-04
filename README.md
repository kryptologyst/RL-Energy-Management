# RL Energy Management

A reinforcement learning project for energy management in smart grids and buildings. This project implements state-of-the-art RL algorithms to optimize battery charging/discharging decisions based on time-of-use pricing and energy demand patterns.

## Features

- **Modern RL Algorithms**: PPO, SAC, TD3, and DQN implementations using stable-baselines3
- **Gymnasium-Compatible Environment**: Clean, well-documented energy management environment
- **Interactive Web Interface**: Streamlit dashboard for training, evaluation, and visualization
- **Comprehensive Visualization**: Learning curves, energy profiles, and interactive dashboards
- **Configuration Management**: YAML-based configuration system
- **Logging & Monitoring**: TensorBoard and Weights & Biases integration
- **Unit Tests**: Comprehensive test suite for all components
- **Type Hints & Documentation**: Full type annotations and docstrings

## 📁 Project Structure

```
├── src/
│   ├── agents/           # RL agent implementations
│   ├── envs/            # Environment definitions
│   └── utils/           # Utility functions and visualization
├── config/              # Configuration files
├── notebooks/           # Jupyter notebooks for analysis
├── tests/               # Unit tests
├── logs/                # Training logs and TensorBoard files
├── models/              # Saved model checkpoints
├── results/             # Training results and visualizations
├── train.py             # Main training script
├── app.py               # Streamlit web interface
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/RL-Energy-Management.git
   cd RL-Energy-Management
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Command Line Training

Train a PPO agent with default settings:
```bash
python train.py --agent ppo --timesteps 50000 --eval --save-model
```

Train different algorithms:
```bash
python train.py --agent sac --timesteps 100000 --wandb
python train.py --agent td3 --timesteps 75000 --tensorboard
```

### Web Interface

Launch the interactive Streamlit dashboard:
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501` to access the dashboard.

### Jupyter Notebooks

Explore the notebooks in the `notebooks/` directory for detailed analysis and experimentation.

## 🔧 Configuration

The project uses YAML configuration files. Key configuration options:

### Environment Settings
```yaml
environment:
  battery_capacity: 10.0      # Battery capacity in kWh
  max_action: 1.0            # Max charge/discharge rate
  initial_battery: 5.0       # Starting battery level
  hours: 24                  # Simulation duration
  price_base: 0.1           # Base electricity price
  price_peak_multiplier: 3.0 # Peak price multiplier
  peak_hours: [18, 22]      # Peak hours (6 PM - 10 PM)
```

### Training Settings
```yaml
training:
  total_timesteps: 100000    # Total training steps
  eval_freq: 10000          # Evaluation frequency
  save_freq: 50000          # Model save frequency
  seed: 42                  # Random seed
```

### Agent Settings
Each algorithm has its own configuration section with hyperparameters optimized for energy management tasks.

## Usage Examples

### Basic Training
```python
from src.envs import make_energy_env
from src.agents import create_agent

# Create environment
env = make_energy_env(
    battery_capacity=15.0,
    max_action=2.0,
    initial_battery=7.5
)

# Create agent
agent = create_agent("ppo", env, {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64
})

# Train agent
agent.train(total_timesteps=100000)

# Evaluate agent
obs, info = env.reset()
done = False
while not done:
    action, _ = agent.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()
```

### Custom Environment
```python
from src.envs import EnergyManagementEnv

# Create custom environment
env = EnergyManagementEnv(
    battery_capacity=20.0,
    max_action=1.5,
    price_base=0.15,
    price_peak_multiplier=2.5,
    peak_hours=(17, 21)  # 5 PM - 9 PM
)
```

### Visualization
```python
from src.utils.visualization import EnergyVisualizer

visualizer = EnergyVisualizer()

# Plot training curves
visualizer.plot_training_curves(rewards, costs)

# Plot energy profile
visualizer.plot_energy_profile(
    battery_levels, prices, demands, actions
)

# Interactive dashboard
visualizer.plot_interactive_dashboard(data)
```

## Testing

Run the test suite:
```bash
pytest tests/ -v
```

Run specific test categories:
```bash
pytest tests/test_rl_energy.py::TestEnergyEnvironment -v
pytest tests/test_rl_energy.py::TestRLAgents -v
pytest tests/test_rl_energy.py::TestIntegration -v
```

## Monitoring and Logging

### TensorBoard
```bash
tensorboard --logdir logs/tensorboard/
```

### Weights & Biases
```bash
python train.py --agent ppo --wandb
```

### Custom Logging
```python
from src.utils import setup_logging

setup_logging(
    log_level="INFO",
    log_file="logs/training.log"
)
```

## Visualization Features

- **Training Curves**: Learning progress with moving averages
- **Energy Profiles**: Battery levels, prices, demands, and actions over time
- **Agent Comparison**: Side-by-side performance comparison
- **Interactive Dashboards**: Plotly-based interactive visualizations
- **Real-time Monitoring**: Live training progress visualization

## Algorithms Implemented

### Proximal Policy Optimization (PPO)
- Stable, sample-efficient policy gradient method
- Good for continuous action spaces
- Default choice for energy management tasks

### Soft Actor-Critic (SAC)
- Off-policy algorithm with entropy regularization
- Excellent sample efficiency
- Good for exploration in continuous spaces

### Twin Delayed Deep Deterministic Policy Gradient (TD3)
- Improved version of DDPG
- Reduces overestimation bias
- Good for deterministic policies

### Deep Q-Network (DQN)
- Classic value-based method
- Good for discrete action spaces
- Stable learning with experience replay

## Architecture

The project follows a modular architecture:

- **Environment Layer**: Gymnasium-compatible energy management environment
- **Agent Layer**: Abstract base class with concrete implementations
- **Utility Layer**: Configuration, logging, and visualization utilities
- **Interface Layer**: Command-line and web interfaces

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Stable Baselines3](https://github.com/DLR-RM/stable-baselines3) for RL algorithms
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) for environment interface
- [Streamlit](https://streamlit.io/) for web interface
- [Plotly](https://plotly.com/) for interactive visualizations

## References

1. Schulman, J., et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347 (2017)
2. Haarnoja, T., et al. "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning." ICML (2018)
3. Fujimoto, S., et al. "Addressing Function Approximation Error in Actor-Critic Methods." ICML (2018)
4. Mnih, V., et al. "Human-level control through deep reinforcement learning." Nature (2015)

## Troubleshooting

### Common Issues

1. **Import Errors**: Make sure you've installed all dependencies and activated the virtual environment
2. **CUDA Issues**: Install PyTorch with CUDA support if using GPU
3. **Memory Issues**: Reduce batch size or use smaller models
4. **Training Instability**: Try different learning rates or hyperparameters

 
# RL-Energy-Management
