#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段二：注入好奇心——实现预测误差即奖励

本脚本实现好奇心驱动的探索学习：
1. ConvLSTM网络预测下一帧
2. MSE作为好奇心奖励
3. PPO算法训练
4. 可视化训练过程和好奇心热力图
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pybullet as p
import pybullet_data
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict
from collections import deque
import os
import json
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from gymnasium import spaces
import gymnasium as gym


class ConvLSTMCell(nn.Module):
    """ConvLSTM单元"""
    
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super(ConvLSTMCell, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=self.padding
        )
        
    def forward(self, x, hidden_state):
        h, c = hidden_state
        
        combined = torch.cat([x, h], dim=1)
        combined_conv = self.conv(combined)
        
        # 分割为4个门
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, (h_next, c_next)
    
    def init_hidden(self, batch_size, height, width, device):
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device)
        )


class ConvLSTM(nn.Module):
    """ConvLSTM网络用于下一帧预测"""
    
    def __init__(self, input_channels=3, hidden_channels=64, kernel_size=3):
        super(ConvLSTM, self).__init__()
        
        self.hidden_channels = hidden_channels
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU()
        )
        
        # ConvLSTM单元
        self.convlstm = ConvLSTMCell(64, hidden_channels, kernel_size)
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(hidden_channels, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, input_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 动作嵌入层
        self.action_embed = nn.Sequential(
            nn.Linear(6, 32),
            nn.ReLU(),
            nn.Linear(32, 64 * 32 * 32)  # 假设特征图大小为32x32
        )
        
    def forward(self, x, action, hidden_state=None):
        """
        x: 当前帧 [batch, channels, height, width]
        action: 动作向量 [batch, 6]
        """
        batch_size = x.size(0)
        device = x.device
        
        # 编码当前帧
        encoded = self.encoder(x)  # [batch, 64, h/2, w/2]
        
        # 初始化隐藏状态
        if hidden_state is None:
            h, w = encoded.shape[2], encoded.shape[3]
            hidden_state = self.convlstm.init_hidden(batch_size, h, w, device)
        
        # 动作嵌入并加到编码特征上
        action_embed = self.action_embed(action.float())
        action_embed = action_embed.view(batch_size, 64, 32, 32)
        
        # 确保尺寸匹配
        if action_embed.shape[2:] != encoded.shape[2:]:
            action_embed = nn.functional.interpolate(
                action_embed, 
                size=encoded.shape[2:],
                mode='bilinear',
                align_corners=False
            )
        
        encoded = encoded + action_embed
        
        # ConvLSTM处理
        h_next, hidden_state = self.convlstm(encoded, hidden_state)
        
        # 解码预测下一帧
        predicted_frame = self.decoder(h_next)
        
        return predicted_frame, hidden_state


class CuriosityEnv(gym.Env):
    """好奇心驱动环境"""
    
    def __init__(self, world, render_mode=None):
        super().__init__()
        
        self.world = world
        self.agent = world.agent
        self.render_mode = render_mode
        
        # 动作空间：6个离散动作
        self.action_space = spaces.Discrete(6)
        
        # 观察空间：RGB图像 (640, 480, 3)
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(480, 640, 3),
            dtype=np.uint8
        )
        
        self.current_step = 0
        self.max_steps = 1000
        
        # 好奇心奖励历史（用于热力图）
        self.curiosity_rewards = []
        self.positions = []
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 重置智能体位置
        self.agent._set_position([0, 0, 0.2])
        self.agent._set_orientation([0, 0, 0, 1])
        
        self.current_step = 0
        self.curiosity_rewards = []
        self.positions = []
        
        obs = self._get_observation()
        return obs, {}
    
    def step(self, action):
        self.current_step += 1
        
        # 记录当前位置
        pos = self.agent.get_position()
        self.positions.append(pos[:2])  # 只记录x, y
        
        # 执行动作
        self.agent.execute_action(action)
        
        # 仿真多步
        for _ in range(10):
            self.world.step()
        
        # 获取下一帧
        next_obs = self._get_observation()
        
        # 好奇心奖励将在外部计算
        reward = 0.0
        self.curiosity_rewards.append(reward)
        
        terminated = False
        truncated = self.current_step >= self.max_steps
        
        return next_obs, reward, terminated, truncated, {}
    
    def _get_observation(self):
        """获取当前观察（RGB图像）"""
        rgb_img = self.agent.capture_rgb_image()
        return rgb_img.astype(np.uint8)
    
    def render(self):
        pass
    
    def close(self):
        pass


class CuriosityCallback(BaseCallback):
    """训练回调：记录好奇心奖励和保存检查点"""
    
    def __init__(self, save_freq=1000, log_dir='./logs/'):
        super().__init__()
        self.save_freq = save_freq
        self.log_dir = log_dir
        self.curiosity_rewards_history = []
        
    def _on_step(self) -> bool:
        # 记录好奇心奖励
        if hasattr(self.locals['self'], 'curiosity_reward'):
            self.curiosity_rewards_history.append(
                self.locals['self'].curiosity_reward
            )
        
        # 定期保存检查点
        if self.n_calls % self.save_freq == 0:
            checkpoint_path = os.path.join(
                self.log_dir,
                f'checkpoint_{self.n_calls}.zip'
            )
            self.model.save(checkpoint_path)
            print(f"\n保存检查点: {checkpoint_path}")
        
        return True


class CuriosityTrainer:
    """好奇心驱动训练器"""
    
    def __init__(self, world, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.world = world
        self.device = torch.device(device)
        
        # 初始化预测网络
        self.predictor = ConvLSTM(
            input_channels=3,
            hidden_channels=64,
            kernel_size=3
        ).to(self.device)
        
        self.optimizer = optim.Adam(self.predictor.parameters(), lr=1e-4)
        self.mse_loss = nn.MSELoss()
        
        # 经验缓冲区
        self.experience_buffer = deque(maxlen=10000)
        
        # 训练统计
        self.training_stats = {
            'total_rewards': [],
            'curiosity_rewards': [],
            'prediction_losses': []
        }
        
    def prepare_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧图像"""
        # 归一化到[0, 1]
        frame = frame.astype(np.float32) / 255.0
        # 转换为CHW格式
        frame = np.transpose(frame, (2, 0, 1))
        # 转换为tensor
        return torch.from_numpy(frame).unsqueeze(0).to(self.device)
    
    def prepare_action(self, action: int) -> torch.Tensor:
        """将离散动作转换为one-hot向量"""
        action_vec = np.zeros(6, dtype=np.float32)
        action_vec[action] = 1.0
        return torch.from_numpy(action_vec).unsqueeze(0).to(self.device)
    
    def compute_curiosity_reward(self, current_frame: np.ndarray, 
                                  action: int, 
                                  next_frame: np.ndarray) -> float:
        """计算好奇心奖励（预测误差）"""
        self.predictor.eval()
        
        with torch.no_grad():
            current_tensor = self.prepare_frame(current_frame)
            action_tensor = self.prepare_action(action)
            next_tensor = self.prepare_frame(next_frame)
            
            # 预测下一帧
            predicted_next, _ = self.predictor(current_tensor, action_tensor)
            
            # 计算MSE
            mse = self.mse_loss(predicted_next, next_tensor).item()
        
        return mse
    
    def train_predictor(self, batch_size=32):
        """训练预测网络"""
        if len(self.experience_buffer) < batch_size:
            return 0.0
        
        self.predictor.train()
        
        # 随机采样批次
        batch = np.random.choice(len(self.experience_buffer), batch_size, replace=False)
        
        total_loss = 0.0
        
        for idx in batch:
            current_frame, action, next_frame = self.experience_buffer[idx]
            
            current_tensor = self.prepare_frame(current_frame)
            action_tensor = self.prepare_action(action)
            next_tensor = self.prepare_frame(next_frame)
            
            # 预测
            predicted_next, _ = self.predictor(current_tensor, action_tensor)
            
            # 计算损失
            loss = self.mse_loss(predicted_next, next_tensor)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / batch_size
        return avg_loss
    
    def train_ppo(self, total_timesteps=100000, save_dir='./checkpoints/'):
        """使用PPO训练智能体"""
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs('./logs/', exist_ok=True)
        
        # 创建环境
        env = CuriosityEnv(self.world)
        
        # 创建回调
        callback = CuriosityCallback(save_freq=1000, log_dir='./logs/')
        
        # 创建PPO模型
        model = PPO(
            'CnnPolicy',
            env,
            verbose=1,
            tensorboard_log='./logs/tensorboard/',
            device=self.device
        )
        
        # 训练循环
        print("开始PPO训练...")
        for iteration in range(total_timesteps // 1000):
            # 收集经验
            obs, _ = env.reset()
            episode_reward = 0
            episode_curiosity = 0
            
            for step in range(1000):
                # 选择动作
                action, _states = model.predict(obs, deterministic=False)
                
                # 执行动作
                next_obs, reward, terminated, truncated, info = env.step(action)
                
                # 计算好奇心奖励
                curiosity_reward = self.compute_curiosity_reward(obs, action, next_obs)
                
                # 存储经验
                self.experience_buffer.append((obs, action, next_obs))
                
                # 更新奖励
                reward = curiosity_reward
                episode_reward += reward
                episode_curiosity += curiosity_reward
                
                # 训练预测器
                pred_loss = self.train_predictor(batch_size=16)
                
                obs = next_obs
                
                if terminated or truncated:
                    break
            
            # 记录统计
            self.training_stats['total_rewards'].append(episode_reward)
            self.training_stats['curiosity_rewards'].append(episode_curiosity)
            
            # 更新PPO模型
            model.learn(total_timesteps=1000, reset_num_timesteps=False, callback=callback)
            
            print(f"Iteration {iteration+1}/{total_timesteps//1000}: "
                  f"Reward={episode_reward:.2f}, "
                  f"Curiosity={episode_curiosity:.4f}, "
                  f"PredLoss={pred_loss:.4f}")
        
        # 保存最终模型
        final_model_path = os.path.join(save_dir, 'final_model')
        model.save(final_model_path)
        print(f"最终模型已保存: {final_model_path}")
        
        return model
    
    def visualize_training(self, save_path='./training_curves.png'):
        """可视化训练曲线"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        # 总奖励曲线
        axes[0].plot(self.training_stats['total_rewards'])
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Total Reward')
        axes[0].set_title('Total Reward Curve')
        axes[0].grid(True)
        
        # 好奇心奖励曲线
        axes[1].plot(self.training_stats['curiosity_rewards'])
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Curiosity Reward')
        axes[1].set_title('Curiosity Reward Curve')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"训练曲线已保存: {save_path}")
    
    def visualize_curiosity_heatmap(self, env, save_path='./curiosity_heatmap.png'):
        """可视化好奇心奖励热力图"""
        # 收集位置-奖励数据
        positions = env.positions
        rewards = env.curiosity_rewards
        
        if len(positions) == 0:
            print("没有数据可绘制热力图")
            return
        
        # 转换为numpy数组
        positions = np.array(positions)
        rewards = np.array(rewards)
        
        # 创建热力图
        plt.figure(figsize=(10, 8))
        
        # 使用散点图，颜色表示奖励大小
        scatter = plt.scatter(
            positions[:, 0], 
            positions[:, 1],
            c=rewards,
            cmap='hot',
            s=50,
            alpha=0.6
        )
        
        plt.colorbar(scatter, label='Curiosity Reward')
        plt.xlabel('X Position (m)')
        plt.ylabel('Y Position (m)')
        plt.title('Curiosity Reward Heatmap')
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        # 标记房间边界
        room_size = env.world.room_size / 2
        plt.xlim(-room_size, room_size)
        plt.ylim(-room_size, room_size)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        print(f"好奇心热力图已保存: {save_path}")


def main():
    """主函数"""
    print("=" * 50)
    print("阶段二：注入好奇心——实现预测误差即奖励")
    print("=" * 50)
    
    # 导入第一阶段的世界
    from phase1_world_setup import VirtualWorld
    
    # 创建世界
    world = VirtualWorld(use_gui=False)  # 训练时使用无GUI模式
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 创建训练器
    trainer = CuriosityTrainer(world)
    
    # 训练PPO
    print("\n开始训练...")
    model = trainer.train_ppo(total_timesteps=10000)  # 可以调整为更大值
    
    # 可视化训练结果
    print("\n生成可视化...")
    trainer.visualize_training()
    
    # 创建可视化环境
    vis_world = VirtualWorld(use_gui=True)
    vis_world.initialize()
    vis_world.create_room()
    vis_world.spawn_random_objects(50)
    vis_world.spawn_agent([0, 0, 0.2])
    
    vis_env = CuriosityEnv(vis_world)
    trainer.visualize_curiosity_heatmap(vis_env)
    
    # 清理
    world.disconnect()
    vis_world.disconnect()
    
    print("\n阶段二完成！")


if __name__ == "__main__":
    main()
