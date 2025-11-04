"""
Streamlit web interface for RL Energy Management

This module provides an interactive web interface for training, evaluating,
and visualizing RL agents for energy management tasks.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from pathlib import Path
import json
import sys
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.envs import make_energy_env
from src.agents import create_agent
from src.utils import load_config, setup_logging
from src.utils.visualization import EnergyVisualizer


# Page configuration
st.set_page_config(
    page_title="RL Energy Management",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<h1 class="main-header">⚡ RL Energy Management Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Agent selection
    agent_type = st.sidebar.selectbox(
        "Select RL Algorithm",
        ["ppo", "sac", "td3", "dqn"],
        help="Choose the reinforcement learning algorithm"
    )
    
    # Environment parameters
    st.sidebar.subheader("Environment Settings")
    battery_capacity = st.sidebar.slider("Battery Capacity (kWh)", 5.0, 20.0, 10.0)
    max_action = st.sidebar.slider("Max Action (kWh)", 0.5, 2.0, 1.0)
    initial_battery = st.sidebar.slider("Initial Battery (kWh)", 0.0, battery_capacity, battery_capacity/2)
    
    # Training parameters
    st.sidebar.subheader("Training Settings")
    total_timesteps = st.sidebar.number_input("Total Timesteps", 1000, 1000000, 50000)
    learning_rate = st.sidebar.number_input("Learning Rate", 1e-5, 1e-2, 3e-4, format="%.0e")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Environment", "🤖 Training", "📊 Evaluation", "📈 Visualization"])
    
    with tab1:
        show_environment_tab(battery_capacity, max_action, initial_battery)
    
    with tab2:
        show_training_tab(agent_type, battery_capacity, max_action, initial_battery, total_timesteps, learning_rate)
    
    with tab3:
        show_evaluation_tab()
    
    with tab4:
        show_visualization_tab()


def show_environment_tab(battery_capacity, max_action, initial_battery):
    """Show environment information and simulation"""
    st.header("🏠 Energy Management Environment")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Environment Overview")
        st.write("""
        The energy management environment simulates a smart home energy system with:
        - **Battery Storage**: Configurable capacity for energy storage
        - **Time-of-Use Pricing**: Dynamic electricity prices throughout the day
        - **Variable Demand**: Changing energy consumption patterns
        - **24-Hour Simulation**: Complete daily energy management cycle
        """)
        
        # Environment parameters
        st.subheader("Current Parameters")
        env_params = {
            "Battery Capacity": f"{battery_capacity} kWh",
            "Max Action": f"{max_action} kWh",
            "Initial Battery": f"{initial_battery} kWh",
            "Simulation Hours": "24 hours",
            "Peak Hours": "6 PM - 10 PM",
            "Base Price": "$0.10/kWh",
            "Peak Price": "$0.30/kWh"
        }
        
        for param, value in env_params.items():
            st.metric(param, value)
    
    with col2:
        st.subheader("Environment Simulation")
        
        if st.button("Run Random Simulation", key="env_sim"):
            # Create environment
            env = make_energy_env(
                battery_capacity=battery_capacity,
                max_action=max_action,
                initial_battery=initial_battery,
                render_mode=None
            )
            
            # Run simulation
            obs, info = env.reset()
            data = {
                "Hour": [],
                "Battery": [],
                "Price": [],
                "Demand": [],
                "Action": [],
                "Cost": []
            }
            
            done = False
            while not done:
                action = env.action_space.sample()
                obs, reward, terminated, truncated, info = env.step(action)
                
                data["Hour"].append(info["time"])
                data["Battery"].append(info["battery_level"])
                data["Price"].append(info["current_price"])
                data["Demand"].append(info["current_demand"])
                data["Action"].append(action[0])
                data["Cost"].append(info["total_cost"])
                
                done = terminated or truncated
            
            env.close()
            
            # Display results
            df = pd.DataFrame(data)
            st.dataframe(df)
            
            # Plot simulation
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Battery Level', 'Price Profile', 'Demand Pattern', 'Actions'),
                specs=[[{"secondary_y": False}, {"secondary_y": False}],
                       [{"secondary_y": False}, {"secondary_y": False}]]
            )
            
            fig.add_trace(
                go.Scatter(x=df["Hour"], y=df["Battery"], mode='lines', name='Battery'),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df["Hour"], y=df["Price"], mode='lines', name='Price'),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(x=df["Hour"], y=df["Demand"], mode='lines', name='Demand'),
                row=2, col=1
            )
            
            fig.add_trace(
                go.Scatter(x=df["Hour"], y=df["Action"], mode='lines', name='Action'),
                row=2, col=2
            )
            
            fig.update_layout(height=600, showlegend=False, title_text="Environment Simulation")
            st.plotly_chart(fig, use_container_width=True)


def show_training_tab(agent_type, battery_capacity, max_action, initial_battery, total_timesteps, learning_rate):
    """Show training interface"""
    st.header("🤖 Agent Training")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"Training {agent_type.upper()} Agent")
        
        # Training configuration
        config = {
            "environment": {
                "battery_capacity": battery_capacity,
                "max_action": max_action,
                "initial_battery": initial_battery,
                "hours": 24,
                "price_base": 0.1,
                "price_peak_multiplier": 3.0,
                "peak_hours": [18, 22],
                "demand_base": 1.0,
                "demand_peak": 2.0
            },
            "agents": {
                agent_type: {
                    "learning_rate": learning_rate,
                    "verbose": 1
                }
            },
            "training": {
                "total_timesteps": total_timesteps,
                "eval_freq": 5000,
                "save_freq": 10000
            }
        }
        
        # Display configuration
        st.json(config)
        
        # Training button
        if st.button("Start Training", key="train_btn"):
            with st.spinner("Training in progress..."):
                try:
                    # Create environment and agent
                    env = make_energy_env(**config["environment"])
                    agent = create_agent(agent_type, env, config["agents"][agent_type])
                    
                    # Train agent
                    agent.train(total_timesteps=total_timesteps)
                    
                    # Save agent
                    model_path = f"models/{agent_type}_trained"
                    agent.save(model_path)
                    
                    st.success(f"Training completed! Model saved to {model_path}")
                    
                    # Store agent in session state
                    st.session_state.trained_agent = agent
                    st.session_state.agent_type = agent_type
                    
                except Exception as e:
                    st.error(f"Training failed: {e}")
                
                finally:
                    env.close()
    
    with col2:
        st.subheader("Training Progress")
        
        # Placeholder for training progress
        if "trained_agent" in st.session_state:
            st.success("✅ Agent trained successfully!")
            st.metric("Agent Type", st.session_state.agent_type.upper())
            st.metric("Timesteps", f"{total_timesteps:,}")
        else:
            st.info("No trained agent available. Start training to see progress.")


def show_evaluation_tab():
    """Show evaluation interface"""
    st.header("📊 Agent Evaluation")
    
    if "trained_agent" not in st.session_state:
        st.warning("No trained agent available. Please train an agent first.")
        return
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Evaluation Settings")
        
        n_episodes = st.number_input("Number of Episodes", 1, 100, 10)
        render_mode = st.selectbox("Render Mode", ["None", "Human"])
        
        if st.button("Run Evaluation", key="eval_btn"):
            with st.spinner("Evaluating agent..."):
                try:
                    # Create evaluation environment
                    env = make_energy_env(render_mode="human" if render_mode == "Human" else None)
                    agent = st.session_state.trained_agent
                    
                    # Run evaluation
                    episode_rewards = []
                    episode_costs = []
                    episode_data = []
                    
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
                        
                        episode_rewards.append(episode_reward)
                        episode_costs.append(episode_cost)
                        episode_data.append({
                            "battery_levels": battery_levels,
                            "prices": prices,
                            "demands": demands,
                            "actions": actions
                        })
                    
                    env.close()
                    
                    # Store results in session state
                    st.session_state.eval_results = {
                        "episode_rewards": episode_rewards,
                        "episode_costs": episode_costs,
                        "episode_data": episode_data
                    }
                    
                    st.success("Evaluation completed!")
                    
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")
    
    with col2:
        st.subheader("Evaluation Results")
        
        if "eval_results" in st.session_state:
            results = st.session_state.eval_results
            
            # Calculate statistics
            mean_reward = np.mean(results["episode_rewards"])
            std_reward = np.std(results["episode_rewards"])
            mean_cost = np.mean(results["episode_costs"])
            std_cost = np.std(results["episode_costs"])
            
            # Display metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean Reward", f"{mean_reward:.2f}")
                st.metric("Reward Std", f"{std_reward:.2f}")
            
            with col2:
                st.metric("Mean Cost", f"{mean_cost:.2f}")
                st.metric("Cost Std", f"{std_cost:.2f}")
            
            # Episode results table
            df = pd.DataFrame({
                "Episode": range(1, len(results["episode_rewards"]) + 1),
                "Reward": results["episode_rewards"],
                "Cost": results["episode_costs"]
            })
            
            st.dataframe(df)
        else:
            st.info("Run evaluation to see results.")


def show_visualization_tab():
    """Show visualization interface"""
    st.header("📈 Data Visualization")
    
    if "eval_results" not in st.session_state:
        st.warning("No evaluation results available. Please run evaluation first.")
        return
    
    results = st.session_state.eval_results
    
    # Select episode to visualize
    episode_idx = st.selectbox(
        "Select Episode to Visualize",
        range(len(results["episode_data"])),
        format_func=lambda x: f"Episode {x + 1}"
    )
    
    episode_data = results["episode_data"][episode_idx]
    
    # Create visualization
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Battery Level', 'Price Profile', 'Demand Pattern', 'Actions'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    hours = list(range(len(episode_data["battery_levels"])))
    
    fig.add_trace(
        go.Scatter(x=hours, y=episode_data["battery_levels"], mode='lines', name='Battery'),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=hours, y=episode_data["prices"], mode='lines', name='Price'),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Scatter(x=hours, y=episode_data["demands"], mode='lines', name='Demand'),
        row=2, col=1
    )
    
    fig.add_trace(
        go.Scatter(x=hours, y=episode_data["actions"], mode='lines', name='Action'),
        row=2, col=2
    )
    
    fig.update_layout(height=600, showlegend=False, title_text=f"Episode {episode_idx + 1} Analysis")
    st.plotly_chart(fig, use_container_width=True)
    
    # Performance comparison
    st.subheader("Performance Comparison")
    
    episodes = list(range(1, len(results["episode_rewards"]) + 1))
    
    fig2 = make_subplots(
        rows=1, cols=2,
        subplot_titles=('Episode Rewards', 'Episode Costs')
    )
    
    fig2.add_trace(
        go.Scatter(x=episodes, y=results["episode_rewards"], mode='lines+markers', name='Rewards'),
        row=1, col=1
    )
    
    fig2.add_trace(
        go.Scatter(x=episodes, y=results["episode_costs"], mode='lines+markers', name='Costs'),
        row=1, col=2
    )
    
    fig2.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
