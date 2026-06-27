#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段四：构建推演能力——世界模型与思维模拟

本脚本为智能体构建"在脑中推演"的能力：
1. 训练基于扩散模型的视频预测器
2. 实现模型预测控制（MPC）模块
3. 现实检验：对比规划与真实执行的差异
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from tqdm import tqdm
import random


@dataclass
class Trajectory:
    """轨迹数据"""
    states: List[np.ndarray]      # 状态序列（帧）
    actions: List[int]            # 动作序列
    rewards: List[float]          # 奖励序列


class DiffusionVideoPredictor(nn.Module):
    """
    基于扩散模型的视频预测器
    输入：当前帧 + 未来N步动作序列
    输出：未来帧序列预测
    """
    
    def __init__(self, image_size: int = 128, num_frames: int = 5, 
                 action_dim: int = 6, diffusion_steps: int = 100):
        super(DiffusionVideoPredictor, self).__init__()
        
        self.image_size = image_size
        self.num_frames = num_frames
        self.action_dim = action_dim
        self.diffusion_steps = diffusion_steps
        
        # U-Net风格的编码器-解码器
        self.encoder = nn.Sequential(
            # 输入：3通道（当前帧）+ 动作嵌入
            nn.Conv2d(3 + action_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        
        # 时间嵌入层（扩散步骤）
        self.time_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 256)
        )
        
        # 中间处理层
        self.middle = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        
        # 解码器
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3 * num_frames, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 动作嵌入层
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim * num_frames, 256),
            nn.ReLU(),
            nn.Linear(256, image_size * image_size)
        )
        
    def forward(self, x_start, actions, t):
        """
        Args:
            x_start: 当前帧 [batch, 3, H, W]
            actions: 动作序列 [batch, num_frames, action_dim]
            t: 扩散时间步 [batch, 1]
        """
        batch_size = x_start.size(0)
        
        # 展平动作序列
        actions_flat = actions.view(batch_size, -1)
        
        # 动作嵌入并reshape为空间特征
        action_embed = self.action_encoder(actions_flat)
        action_embed = action_embed.view(batch_size, 1, self.image_size, self.image_size)
        action_embed = action_embed.expand(-1, self.action_dim, -1, -1)
        
        # 拼接当前帧和动作嵌入
        x = torch.cat([x_start, action_embed], dim=1)
        
        # 编码
        x = self.encoder(x)
        
        # 时间嵌入
        t_embed = self.time_embed(t.float())
        t_embed = t_embed.view(batch_size, 256, 1, 1)
        x = x + t_embed
        
        # 中间处理
        x = self.middle(x)
        
        # 解码
        x = self.decoder(x)
        
        # reshape为多帧 [batch, num_frames, 3, H, W]
        x = x.view(batch_size, self.num_frames, 3, self.image_size, self.image_size)
        
        return x
    
    def add_noise(self, x, t, noise=None):
        """添加噪声（扩散过程）"""
        if noise is None:
            noise = torch.randn_like(x)
        
        # 简化的噪声调度
        alpha = 1.0 - 0.1 * (t.float() / self.diffusion_steps)
        alpha = alpha.view(-1, 1, 1, 1, 1)
        
        noisy_x = alpha * x + (1 - alpha) * noise
        
        return noisy_x, noise
    
    def sample(self, x_start, actions, num_samples: int = 1):
        """
        采样生成未来帧序列
        使用反向扩散过程
        """
        self.eval()
        
        with torch.no_grad():
            batch_size = x_start.size(0)
            
            # 从纯噪声开始
            x = torch.randn(
                batch_size, 
                self.num_frames, 
                3, 
                self.image_size, 
                self.image_size,
                device=x_start.device
            )
            
            # 反向扩散
            for t in reversed(range(self.diffusion_steps)):
                t_tensor = torch.full((batch_size, 1), t, device=x_start.device)
                
                # 预测噪声
                predicted_noise = self.forward(x_start, actions, t_tensor)
                
                # 去噪
                alpha = 1.0 - 0.1 * (t / self.diffusion_steps)
                x = (x - (1 - alpha) * predicted_noise) / alpha
                
                # 添加少量噪声（除了最后一步）
                if t > 0:
                    noise = torch.randn_like(x) * 0.01
                    x = x + noise
            
            return x


class WorldModelTrainer:
    """世界模型训练器"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = torch.device(device)
        
        # 初始化视频预测器
        self.predictor = DiffusionVideoPredictor(
            image_size=128,
            num_frames=5,
            action_dim=6,
            diffusion_steps=100
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-4)
        self.mse_loss = nn.MSELoss()
        
        # 训练统计
        self.training_losses = []
        
    def prepare_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧"""
        # 调整尺寸
        import cv2
        frame = cv2.resize(frame, (128, 128))
        
        # 归一化到[0, 1]
        frame = frame.astype(np.float32) / 255.0
        
        # 转换为CHW格式
        frame = np.transpose(frame, (2, 0, 1))
        
        return torch.from_numpy(frame).unsqueeze(0).to(self.device)
    
    def prepare_actions(self, actions: List[int]) -> torch.Tensor:
        """准备动作序列"""
        action_tensors = []
        for action in actions:
            action_vec = np.zeros(6, dtype=np.float32)
            action_vec[action] = 1.0
            action_tensors.append(action_vec)
        
        return torch.from_numpy(np.array(action_tensors)).unsqueeze(0).to(self.device)
    
    def train_step(self, trajectories: List[Trajectory], batch_size: int = 16):
        """训练一步"""
        if len(trajectories) < batch_size:
            return 0.0
        
        self.predictor.train()
        
        # 随机采样批次
        batch_indices = random.sample(range(len(trajectories)), batch_size)
        
        total_loss = 0.0
        
        for idx in batch_indices:
            trajectory = trajectories[idx]
            
            if len(trajectory.states) < 6:  # 需要至少6帧（1当前+5未来）
                continue
            
            # 随机选择起始点
            start_idx = random.randint(0, len(trajectory.states) - 6)
            
            # 当前帧
            current_frame = self.prepare_frame(trajectory.states[start_idx])
            
            # 未来5帧
            future_frames = []
            for i in range(1, 6):
                future_frame = self.prepare_frame(trajectory.states[start_idx + i])
                future_frames.append(future_frame)
            future_frames = torch.cat(future_frames, dim=0)  # [5, 3, H, W]
            future_frames = future_frames.unsqueeze(0)  # [1, 5, 3, H, W]
            
            # 动作序列
            actions = trajectory.actions[start_idx:start_idx + 5]
            actions_tensor = self.prepare_actions(actions)
            
            # 扩散时间步
            t = torch.randint(0, 100, (1, 1), device=self.device)
            
            # 添加噪声
            noisy_future, noise = self.predictor.add_noise(future_frames, t)
            
            # 预测
            predicted_future = self.predictor(current_frame, actions_tensor, t)
            
            # 计算损失
            loss = self.mse_loss(predicted_future, noise)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / batch_size
        self.training_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self, trajectories: List[Trajectory], epochs: int = 100, 
              batch_size: int = 16):
        """完整训练循环"""
        print(f"开始训练世界模型，共 {len(trajectories)} 条轨迹，{epochs} 个epoch...")
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            num_steps = 0
            
            # 每个epoch训练多个批次
            steps_per_epoch = min(100, len(trajectories) // batch_size)
            
            for _ in range(steps_per_epoch):
                loss = self.train_step(trajectories, batch_size)
                epoch_loss += loss
                num_steps += 1
            
            avg_epoch_loss = epoch_loss / max(num_steps, 1)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_epoch_loss:.4f}")
        
        print("世界模型训练完成")
    
    def save(self, path: str = './checkpoints/world_model.pth'):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.predictor.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'training_losses': self.training_losses
        }, path)
        print(f"世界模型已保存到 {path}")
    
    def load(self, path: str = './checkpoints/world_model.pth'):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.predictor.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.training_losses = checkpoint['training_losses']
        print(f"世界模型已从 {path} 加载")


class MPCPlanner:
    """
    模型预测控制（MPC）规划器
    在"想象"中采样动作序列，使用世界模型预测结果
    """
    
    def __init__(self, world_model: WorldModelTrainer, horizon: int = 5,
                 num_samples: int = 1000):
        """
        Args:
            world_model: 训练好的世界模型
            horizon: 规划 horizon（步数）
            num_samples: 采样的动作序列数量
        """
        self.world_model = world_model
        self.horizon = horizon
        self.num_samples = num_samples
        
        self.device = world_model.device
        
    def sample_action_sequences(self) -> List[List[int]]:
        """随机采样动作序列"""
        sequences = []
        
        for _ in range(self.num_samples):
            seq = [random.randint(0, 5) for _ in range(self.horizon)]
            sequences.append(seq)
        
        return sequences
    
    def predict_trajectory(self, current_frame: np.ndarray, 
                           action_sequence: List[int]) -> np.ndarray:
        """
        使用世界模型预测轨迹
        返回预测的最终帧
        """
        self.world_model.predictor.eval()
        
        with torch.no_grad():
            # 准备输入
            current_tensor = self.world_model.prepare_frame(current_frame)
            actions_tensor = self.world_model.prepare_actions(action_sequence)
            
            # 预测未来帧
            t = torch.zeros((1, 1), device=self.device)
            predicted_frames = self.world_model.predictor.sample(
                current_tensor, actions_tensor
            )
            
            # 获取最后一帧
            final_frame = predicted_frames[0, -1].cpu().numpy()
            final_frame = np.transpose(final_frame, (1, 2, 0))  # CHW -> HWC
            final_frame = (final_frame * 255).astype(np.uint8)
        
        return final_frame
    
    def plan(self, current_frame: np.ndarray, 
             goal_frame: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """
        规划动作序列
        选择使最终帧最接近目标帧的动作序列
        
        Returns:
            best_action_sequence: 最佳动作序列
            best_predicted_frame: 最佳预测最终帧
        """
        print(f"MPC规划中：采样 {self.num_samples} 条动作序列...")
        
        # 采样动作序列
        action_sequences = self.sample_action_sequences()
        
        best_sequence = None
        best_frame = None
        best_similarity = -1.0
        
        # 评估每个序列
        for seq in tqdm(action_sequences, desc="评估动作序列"):
            predicted_frame = self.predict_trajectory(current_frame, seq)
            
            # 计算与目标帧的相似度
            similarity = self._compute_similarity(predicted_frame, goal_frame)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_sequence = seq
                best_frame = predicted_frame
        
        print(f"最佳序列相似度: {best_similarity:.4f}")
        
        return best_sequence, best_frame
    
    def _compute_similarity(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """计算两帧之间的相似度（使用SSIM或简单的像素相关性）"""
        # 调整尺寸以匹配
        import cv2
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
        
        # 转换为灰度
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_RGB2GRAY).astype(float)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_RGB2GRAY).astype(float)
        
        # 计算归一化互相关
        correlation = np.corrcoef(gray1.flatten(), gray2.flatten())[0, 1]
        
        return correlation


class RealityChecker:
    """
    现实检验器
    在真实环境中执行规划的动作序列，对比规划与实际的差异
    """
    
    def __init__(self, world, agent):
        self.world = world
        self.agent = agent
        
        # 检验记录
        self.check_results = []
        
    def execute_and_compare(self, planned_actions: List[int], 
                            planned_final_frame: np.ndarray) -> Dict:
        """
        在真实环境中执行规划的动作序列
        对比规划终态与真实终态
        
        Returns:
            检验结果字典
        """
        # 记录初始状态
        initial_frame = self.agent.capture_rgb_image()
        initial_position = self.agent.get_position()
        
        # 执行动作序列
        actual_frames = [initial_frame]
        for action in planned_actions:
            self.agent.execute_action(action)
            
            # 仿真多步
            for _ in range(10):
                self.world.step()
            
            # 记录帧
            frame = self.agent.capture_rgb_image()
            actual_frames.append(frame)
        
        # 获取真实最终帧
        actual_final_frame = actual_frames[-1]
        actual_final_position = self.agent.get_position()
        
        # 计算差异
        frame_diff = self._compute_frame_difference(
            planned_final_frame, actual_final_frame
        )
        
        position_diff = np.linalg.norm(
            np.array(initial_position) - np.array(actual_final_position)
        )
        
        result = {
            'planned_actions': planned_actions,
            'planned_final_frame': planned_final_frame,
            'actual_final_frame': actual_final_frame,
            'frame_difference': frame_diff,
            'position_difference': position_diff,
            'initial_position': initial_position,
            'actual_final_position': actual_final_position
        }
        
        self.check_results.append(result)
        
        return result
    
    def _compute_frame_difference(self, frame1: np.ndarray, 
                                   frame2: np.ndarray) -> float:
        """计算两帧之间的差异（MSE）"""
        import cv2
        
        # 调整尺寸以匹配
        if frame1.shape != frame2.shape:
            frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
        
        # 计算MSE
        mse = np.mean((frame1.astype(float) - frame2.astype(float)) ** 2)
        
        return mse
    
    def compute_accuracy(self) -> float:
        """计算思维准确率（基于帧差异）"""
        if not self.check_results:
            return 0.0
        
        # 使用归一化的相似度作为准确率
        similarities = []
        for result in self.check_results:
            mse = result['frame_difference']
            # 将MSE转换为相似度（假设最大MSE为255^2）
            similarity = 1.0 - (mse / (255.0 ** 2))
            similarities.append(similarity)
        
        return np.mean(similarities)
    
    def visualize_comparison(self, result: Dict, save_path: str = './reality_check.png'):
        """可视化规划 vs 真实结果"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 规划最终帧
        axes[0, 0].imshow(result['planned_final_frame'])
        axes[0, 0].set_title('Planned Final Frame')
        axes[0, 0].axis('off')
        
        # 真实最终帧
        axes[0, 1].imshow(result['actual_final_frame'])
        axes[0, 1].set_title('Actual Final Frame')
        axes[0, 1].axis('off')
        
        # 差异图
        import cv2
        planned = cv2.cvtColor(result['planned_final_frame'], cv2.COLOR_RGB2GRAY)
        actual = cv2.cvtColor(result['actual_final_frame'], cv2.COLOR_RGB2GRAY)
        
        if planned.shape != actual.shape:
            actual = cv2.resize(actual, (planned.shape[1], planned.shape[0]))
        
        diff = np.abs(planned.astype(float) - actual.astype(float))
        diff = (diff / diff.max() * 255).astype(np.uint8)
        
        axes[1, 0].imshow(diff, cmap='hot')
        axes[1, 0].set_title(f'Difference (MSE: {result["frame_difference"]:.2f})')
        axes[1, 0].axis('off')
        
        # 统计信息
        axes[1, 1].axis('off')
        info_text = f"""
        Reality Check Results
        =====================
        Planned Actions: {result['planned_actions']}
        
        Position Difference: {result['position_difference']:.4f} m
        Frame MSE: {result['frame_difference']:.2f}
        
        Initial Position: {result['initial_position']}
        Actual Final Position: {result['actual_final_position']}
        """
        axes[1, 1].text(0.1, 0.5, info_text, fontsize=12, 
                        verticalalignment='center', fontfamily='monospace')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        
        print(f"现实检验可视化已保存到 {save_path}")
    
    def get_improvement_data(self) -> List[Dict]:
        """获取用于微调世界模型的数据"""
        improvement_data = []
        
        for result in self.check_results:
            improvement_data.append({
                'planned_actions': result['planned_actions'],
                'predicted_frame': result['planned_final_frame'],
                'actual_frame': result['actual_final_frame'],
                'error': result['frame_difference']
            })
        
        return improvement_data


def collect_training_trajectories(world, num_trajectories: int = 100,
                                   max_steps: int = 50) -> List[Trajectory]:
    """
    收集训练数据
    使用随机策略收集轨迹
    """
    print(f"开始收集训练数据，共 {num_trajectories} 条轨迹...")
    
    trajectories = []
    
    for traj_idx in range(num_trajectories):
        # 重置智能体位置
        world.agent._set_position([0, 0, 0.2])
        world.agent._set_orientation([0, 0, 0, 1])
        
        states = []
        actions = []
        rewards = []
        
        # 收集初始帧
        frame = world.agent.capture_rgb_image()
        states.append(frame)
        
        for step in range(max_steps):
            # 随机动作
            action = random.randint(0, 5)
            actions.append(action)
            
            # 执行动作
            world.agent.execute_action(action)
            
            # 仿真
            for _ in range(10):
                world.step()
            
            # 获取下一帧
            next_frame = world.agent.capture_rgb_image()
            states.append(next_frame)
            
            # 简化的奖励（像素变化）
            reward = np.mean(np.abs(frame.astype(float) - next_frame.astype(float))) / 255.0
            rewards.append(reward)
            
            frame = next_frame
        
        trajectory = Trajectory(
            states=states,
            actions=actions,
            rewards=rewards
        )
        
        trajectories.append(trajectory)
        
        if (traj_idx + 1) % 10 == 0:
            print(f"已收集 {traj_idx + 1}/{num_trajectories} 条轨迹")
    
    print(f"数据收集完成，共 {len(trajectories)} 条轨迹")
    
    return trajectories


def main():
    """主函数"""
    print("=" * 50)
    print("阶段四：构建推演能力——世界模型与思维模拟")
    print("=" * 50)
    
    # 导入第一阶段的世界
    from phase1_world_setup import VirtualWorld
    
    # 创建世界（无GUI模式）
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 收集训练数据
    trajectories = collect_training_trajectories(world, num_trajectories=100, max_steps=50)
    
    # 训练世界模型
    trainer = WorldModelTrainer()
    trainer.train(trajectories, epochs=50, batch_size=16)
    
    # 保存模型
    trainer.save()
    
    # 创建MPC规划器
    planner = MPCPlanner(trainer, horizon=5, num_samples=100)
    
    # 创建现实检验器
    checker = RealityChecker(world, world.agent)
    
    # 演示规划与现实检验
    print("\n=== 演示：规划与现实检验 ===")
    
    # 重置智能体
    world.agent._set_position([0, 0, 0.2])
    world.agent._set_orientation([0, 0, 0, 1])
    
    # 获取当前帧
    current_frame = world.agent.capture_rgb_image()
    
    # 随机生成一个目标帧（实际应用中可以是用户指定的目标）
    # 这里通过执行一些动作来生成目标
    for _ in range(10):
        world.agent.execute_action(random.randint(0, 3))
        for _ in range(10):
            world.step()
    goal_frame = world.agent.capture_rgb_image()
    
    # 重置回初始状态
    world.agent._set_position([0, 0, 0.2])
    world.agent._set_orientation([0, 0, 0, 1])
    for _ in range(10):
        world.step()
    
    # 规划
    best_actions, predicted_frame = planner.plan(current_frame, goal_frame)
    
    # 现实检验
    result = checker.execute_and_compare(best_actions, predicted_frame)
    
    # 可视化
    checker.visualize_comparison(result)
    
    # 计算准确率
    accuracy = checker.compute_accuracy()
    print(f"\n思维准确率: {accuracy:.4f}")
    
    # 清理
    world.disconnect()
    
    print("\n阶段四完成！")


if __name__ == "__main__":
    main()
