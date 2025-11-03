import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from gymnasium.wrappers import RecordVideo
import os

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENV_ID = "CartPole-v1"
GAMMA = 0.99
LEARNING_RATE = 1e-2
EPISODES = 1000
PRINT_FREQ = 25

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=128, output_dim=2):
        super(PolicyNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return F.softmax(self.network(x), dim=-1)

def compute_returns(rewards, gamma=GAMMA):
    """Compute discounted returns for each timestep"""
    returns = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    return torch.tensor(returns, dtype=torch.float32, device=DEVICE)

def reinforce_update(policy_net, optimizer, log_probs, rewards):
    """Perform REINFORCE policy gradient update"""
    # Compute returns
    returns = compute_returns(rewards)
    
    # Normalize returns to reduce variance
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    
    # Compute policy loss
    policy_loss = []
    for log_prob, R in zip(log_probs, returns):
        policy_loss.append(-log_prob * R)
    
    # Update policy
    optimizer.zero_grad()
    policy_loss = torch.stack(policy_loss).sum()
    policy_loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)
    optimizer.step()
    
    return policy_loss.item()

def record_video(policy_net, video_folder="videos", num_episodes=3):
    """Record videos of the trained agent playing CartPole"""
    
    # Create video directory
    os.makedirs(video_folder, exist_ok=True)
    
    # Create environment with video recording
    env = gym.make(ENV_ID, render_mode="rgb_array")
    env = RecordVideo(
        env, 
        video_folder=video_folder,
        episode_trigger=lambda episode_id: True,  # Record all episodes
        name_prefix="cartpole_reinforce"
    )
    
    print(f"\nRecording {num_episodes} episodes...")
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        step_count = 0
        
        while True:
            # Convert state to tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            
            # Get action probabilities
            with torch.no_grad():
                action_probs = policy_net(state_tensor)
            
            # Take the most likely action (greedy policy for recording)
            action = torch.argmax(action_probs, dim=1).item()
            
            # Take step
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            step_count += 1
            
            if terminated or truncated:
                break
        
        print(f"Video Episode {episode+1}: {step_count} steps, Reward: {episode_reward}")
    
    env.close()
    print(f"Videos saved to: {os.path.abspath(video_folder)}")

def main():
    # Create environment
    env = gym.make(ENV_ID)
    
    # Create policy network
    policy_net = PolicyNetwork().to(DEVICE)
    optimizer = torch.optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    episode_rewards = []
    running_reward = 0
    
    for episode in range(EPISODES):
        state, _ = env.reset()
        episode_reward = 0
        log_probs = []
        rewards = []
        
        # Collect episode
        while True:
            # Convert state to tensor
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            
            # Get action probabilities
            action_probs = policy_net(state_tensor)
            
            # Sample action
            dist = Categorical(action_probs)
            action = dist.sample()
            
            # Store log probability
            log_probs.append(dist.log_prob(action))
            
            # Take step
            state, reward, terminated, truncated, _ = env.step(action.item())
            rewards.append(reward)
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        # Update policy
        loss = reinforce_update(policy_net, optimizer, log_probs, rewards)
        
        # Track performance
        episode_rewards.append(episode_reward)
        running_reward = 0.05 * episode_reward + 0.95 * running_reward
        
        # Print progress
        if (episode + 1) % PRINT_FREQ == 0:
            print(f"Episode {episode+1:4d}, Reward: {episode_reward:6.1f}, "
                  f"Running Avg: {running_reward:6.1f}, Loss: {loss:8.3f}")
        
        # Check if solved
        if running_reward > 475:
            print(f"\nSolved! Running average: {running_reward:.1f} at episode {episode+1}")
            break
    
    env.close()
    
    # Plot results
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards)
    plt.title('Episode Rewards')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    
    plt.subplot(1, 2, 2)
    running_avg = []
    avg = 0
    for r in episode_rewards:
        avg = 0.05 * r + 0.95 * avg
        running_avg.append(avg)
    plt.plot(running_avg)
    plt.title('Running Average Reward')
    plt.xlabel('Episode')
    plt.ylabel('Running Average')
    plt.axhline(y=475, color='r', linestyle='--', label='Solved Threshold')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('reinforce_training_results.png')
    print("Training results saved to reinforce_training_results.png")
    
    # Save the trained model
    torch.save(policy_net.state_dict(), 'trained_cartpole_model.pth')
    print("Model saved to trained_cartpole_model.pth")
    
    # Record videos of the trained agent
    try:
        record_video(policy_net, video_folder="videos", num_episodes=3)
    except Exception as e:
        print(f"Video recording failed: {e}")
        print("Make sure you have the required video dependencies installed:")
        print("pip install moviepy")
        print("or install ffmpeg on your system")
    
    return policy_net

if __name__ == "__main__":
    trained_model = main()