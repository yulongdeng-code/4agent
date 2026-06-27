#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段三：提取意外——收集并归类惊奇事件

本脚本实现惊奇事件的自动收集与聚类：
1. 在线事件检测器（滑动窗口检测高好奇心奖励）
2. 经验回放缓存（保存为.pkl）
3. SimCLR对比学习进行无监督聚类
4. 可视化每个簇的典型范例
5. 自动生成语义标签
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import os
import random
from typing import List, Tuple, Dict, Optional
from collections import deque
from dataclasses import dataclass, field
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


@dataclass
class SurpriseEvent:
    """惊奇事件数据结构"""
    event_id: int
    start_frame: np.ndarray           # 起始帧 (H, W, 3)
    action_sequence: List[int]        # 动作序列
    end_frame: np.ndarray             # 结果帧 (H, W, 3)
    reward_values: List[float]        # 每步的奖励值
    avg_reward: float                 # 平均奖励
    position: Tuple[float, float]     # 事件发生位置
    timestamp: int                    # 时间戳（步数）
    
    def to_dict(self) -> Dict:
        """转换为字典（用于序列化）"""
        return {
            'event_id': self.event_id,
            'start_frame': self.start_frame,
            'action_sequence': self.action_sequence,
            'end_frame': self.end_frame,
            'reward_values': self.reward_values,
            'avg_reward': self.avg_reward,
            'position': self.position,
            'timestamp': self.timestamp
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'SurpriseEvent':
        """从字典恢复"""
        return cls(**data)


class EventDetector:
    """在线事件检测器"""
    
    def __init__(self, window_size: int = 20, threshold: float = 0.05):
        """
        Args:
            window_size: 滑动窗口大小（步数）
            threshold: 平均好奇心奖励阈值
        """
        self.window_size = window_size
        self.threshold = threshold
        
        # 滑动窗口
        self.reward_window = deque(maxlen=window_size)
        self.frame_window = deque(maxlen=window_size)
        self.action_window = deque(maxlen=window_size)
        
        # 事件计数
        self.event_counter = 0
        
        # 检测状态
        self.in_event = False
        self.event_start_idx = 0
        
    def update(self, frame: np.ndarray, action: int, reward: float, 
               position: Tuple[float, float], step: int) -> Optional[SurpriseEvent]:
        """
        更新检测器，返回检测到的惊奇事件（如果有）
        
        Args:
            frame: 当前帧
            action: 执行的动作
            reward: 好奇心奖励
            position: 当前位置
            step: 当前步数
        
        Returns:
            如果检测到惊奇事件，返回SurpriseEvent对象，否则返回None
        """
        self.reward_window.append(reward)
        self.frame_window.append(frame.copy())
        self.action_window.append(action)
        
        # 窗口未满时不检测
        if len(self.reward_window) < self.window_size:
            return None
        
        # 计算窗口内平均奖励
        avg_reward = np.mean(self.reward_window)
        
        # 检测是否超过阈值
        if avg_reward > self.threshold:
            if not self.in_event:
                # 事件开始
                self.in_event = True
                self.event_start_idx = step - self.window_size + 1
        else:
            if self.in_event:
                # 事件结束，创建惊奇事件
                event = self._create_event(position, step)
                self.in_event = False
                return event
        
        return None
    
    def _create_event(self, position: Tuple[float, float], 
                      end_step: int) -> SurpriseEvent:
        """创建惊奇事件"""
        frames = list(self.frame_window)
        actions = list(self.action_window)
        rewards = list(self.reward_window)
        
        event = SurpriseEvent(
            event_id=self.event_counter,
            start_frame=frames[0],
            action_sequence=actions,
            end_frame=frames[-1],
            reward_values=rewards,
            avg_reward=np.mean(rewards),
            position=position,
            timestamp=end_step
        )
        
        self.event_counter += 1
        return event
    
    def reset(self):
        """重置检测器"""
        self.reward_window.clear()
        self.frame_window.clear()
        self.action_window.clear()
        self.in_event = False


class EventBuffer:
    """事件缓冲区，保存惊奇事件到.pkl文件"""
    
    def __init__(self, save_path: str = './surprise_events.pkl'):
        self.save_path = save_path
        self.events: List[SurpriseEvent] = []
        
    def add_event(self, event: SurpriseEvent):
        """添加事件"""
        self.events.append(event)
        
    def save(self):
        """保存所有事件到.pkl文件"""
        data = [event.to_dict() for event in self.events]
        with open(self.save_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"已保存 {len(self.events)} 个惊奇事件到 {self.save_path}")
    
    def load(self):
        """从.pkl文件加载事件"""
        if not os.path.exists(self.save_path):
            print(f"文件不存在: {self.save_path}")
            return
        
        with open(self.save_path, 'rb') as f:
            data = pickle.load(f)
        
        self.events = [SurpriseEvent.from_dict(d) for d in data]
        print(f"已加载 {len(self.events)} 个惊奇事件")
    
    def __len__(self):
        return len(self.events)


class SimCLR(nn.Module):
    """
    SimCLR对比学习模型
    用于对惊奇事件进行无监督表征学习
    """
    
    def __init__(self, feature_dim: int = 128, temperature: float = 0.5):
        super(SimCLR, self).__init__()
        
        self.temperature = temperature
        
        # 编码器（ResNet风格的卷积网络）
        self.encoder = nn.Sequential(
            # 第一层
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            
            # 第二层
            nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # 第三层
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # 第四层
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            # 全局平均池化
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # 投影头
        self.projector = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, feature_dim)
        )
        
    def forward(self, x):
        """前向传播，返回特征和投影"""
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        projections = self.projector(features)
        return features, projections
    
    def get_features(self, x):
        """只获取特征（用于聚类）"""
        with torch.no_grad():
            features, _ = self.forward(x)
        return features


class ContrastiveLoss(nn.Module):
    """SimCLR对比损失（NT-Xent）"""
    
    def __init__(self, temperature: float = 0.5):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
    
    def forward(self, z_i, z_j):
        """
        z_i, z_j: 两个增强视图的投影 [batch_size, feature_dim]
        """
        batch_size = z_i.size(0)
        
        # 归一化
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # 拼接
        representations = torch.cat([z_i, z_j], dim=0)
        
        # 计算相似度矩阵
        similarity_matrix = F.cosine_similarity(
            representations.unsqueeze(1),
            representations.unsqueeze(0),
            dim=2
        )
        
        # 提取正样本对
        sim_ij = torch.diag(similarity_matrix, batch_size)
        sim_ji = torch.diag(similarity_matrix, -batch_size)
        positives = torch.cat([sim_ij, sim_ji], dim=0)
        
        # 掩码，排除自身
        mask = (~torch.eye(2 * batch_size, 2 * batch_size, dtype=bool)).to(z_i.device)
        
        # 分母
        numerator = torch.exp(positives / self.temperature)
        denominator = torch.exp(similarity_matrix / self.temperature) * mask.float()
        denominator = denominator.sum(dim=1)
        
        # 损失
        loss = -torch.log(numerator / denominator).mean()
        
        return loss


class EventClusterer:
    """事件聚类器"""
    
    def __init__(self, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = torch.device(device)
        
        # SimCLR模型
        self.model = SimCLR(feature_dim=128).to(self.device)
        self.criterion = ContrastiveLoss(temperature=0.5)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        
        # 聚类结果
        self.cluster_labels = None
        self.cluster_centers = None
        
    def prepare_event_input(self, event: SurpriseEvent) -> np.ndarray:
        """
        准备事件输入：首帧与末帧之差作为变化表征
        """
        start = event.start_frame.astype(np.float32) / 255.0
        end = event.end_frame.astype(np.float32) / 255.0
        
        # 计算差异
        diff = np.abs(end - start)
        
        # 调整尺寸到固定大小（例如 128x128）
        diff = self._resize_image(diff, (128, 128))
        
        return diff
    
    def _resize_image(self, img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
        """简单的图像resize"""
        import cv2
        return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
    
    def augment(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """数据增强：生成两个增强视图"""
        # 增强1：随机裁剪 + 颜色抖动
        x1 = self._random_crop(x)
        x1 = self._color_jitter(x1)
        
        # 增强2：随机翻转 + 轻微旋转
        x2 = self._random_flip(x)
        x2 = self._random_rotation(x2)
        
        return x1, x2
    
    def _random_crop(self, x: torch.Tensor) -> torch.Tensor:
        """随机裁剪"""
        _, _, h, w = x.shape
        crop_size = int(0.8 * min(h, w))
        
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)
        
        x_cropped = x[:, :, top:top+crop_size, left:left+crop_size]
        return F.interpolate(x_cropped, size=(h, w), mode='bilinear', align_corners=False)
    
    def _color_jitter(self, x: torch.Tensor) -> torch.Tensor:
        """颜色抖动"""
        # 随机亮度
        brightness = random.uniform(0.8, 1.2)
        x = x * brightness
        
        # 随机对比度
        contrast = random.uniform(0.8, 1.2)
        mean = x.mean(dim=[2, 3], keepdim=True)
        x = (x - mean) * contrast + mean
        
        return torch.clamp(x, 0, 1)
    
    def _random_flip(self, x: torch.Tensor) -> torch.Tensor:
        """随机水平翻转"""
        if random.random() > 0.5:
            x = torch.flip(x, [3])
        return x
    
    def _random_rotation(self, x: torch.Tensor) -> torch.Tensor:
        """轻微旋转（通过仿射变换）"""
        angle = random.uniform(-10, 10)
        theta = torch.tensor([
            [np.cos(np.radians(angle)), -np.sin(np.radians(angle)), 0],
            [np.sin(np.radians(angle)), np.cos(np.radians(angle)), 0]
        ], dtype=torch.float32).to(x.device)
        theta = theta.unsqueeze(0).repeat(x.shape[0], 1, 1)
        
        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        
        return x
    
    def train_simclr(self, events: List[SurpriseEvent], epochs: int = 50, 
                     batch_size: int = 32):
        """训练SimCLR模型"""
        print(f"开始训练SimCLR，共 {len(events)} 个事件，{epochs} 个epoch...")
        
        self.model.train()
        
        # 准备数据
        event_diffs = []
        for event in events:
            diff = self.prepare_event_input(event)
            # 转换为tensor (C, H, W)
            diff_tensor = torch.from_numpy(diff.transpose(2, 0, 1)).float()
            event_diffs.append(diff_tensor)
        
        event_diffs = torch.stack(event_diffs)
        
        # 训练循环
        for epoch in range(epochs):
            # 打乱数据
            indices = torch.randperm(len(event_diffs))
            event_diffs = event_diffs[indices]
            
            total_loss = 0.0
            num_batches = 0
            
            for i in range(0, len(event_diffs), batch_size):
                batch = event_diffs[i:i+batch_size].to(self.device)
                
                if batch.size(0) < 2:
                    continue
                
                # 生成两个增强视图
                x_i, x_j = self.augment(batch)
                
                # 前向传播
                _, z_i = self.model(x_i)
                _, z_j = self.model(x_j)
                
                # 计算损失
                loss = self.criterion(z_i, z_j)
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / max(num_batches, 1)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        print("SimCLR训练完成")
    
    def extract_features(self, events: List[SurpriseEvent]) -> np.ndarray:
        """提取事件特征"""
        self.model.eval()
        
        features = []
        with torch.no_grad():
            for event in events:
                diff = self.prepare_event_input(event)
                diff_tensor = torch.from_numpy(diff.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)
                
                feat, _ = self.model(diff_tensor)
                features.append(feat.cpu().numpy().flatten())
        
        return np.array(features)
    
    def cluster_events(self, events: List[SurpriseEvent], n_clusters: int = 5):
        """对事件进行聚类"""
        print(f"开始聚类，共 {len(events)} 个事件，{n_clusters} 个簇...")
        
        # 提取特征
        features = self.extract_features(events)
        
        # K-Means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = kmeans.fit_predict(features)
        self.cluster_centers = kmeans.cluster_centers_
        
        print(f"聚类完成，共 {n_clusters} 个簇")
        
        return self.cluster_labels
    
    def visualize_clusters(self, events: List[SurpriseEvent], 
                           save_dir: str = './cluster_visualizations/'):
        """可视化聚类结果"""
        os.makedirs(save_dir, exist_ok=True)
        
        # 提取特征用于降维可视化
        features = self.extract_features(events)
        
        # t-SNE降维
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features)-1))
        features_2d = tsne.fit_transform(features)
        
        # 绘制t-SNE图
        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(
            features_2d[:, 0], 
            features_2d[:, 1],
            c=self.cluster_labels,
            cmap='tab10',
            s=100,
            alpha=0.7
        )
        plt.colorbar(scatter, label='Cluster')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.title('Event Clusters (t-SNE)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'tsne_clusters.png'), dpi=150)
        plt.close()
        
        # 为每个簇生成典型范例
        n_clusters = len(set(self.cluster_labels))
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                continue
            
            # 选择距离簇中心最近的样本作为典型范例
            cluster_features = features[cluster_indices]
            distances = np.linalg.norm(
                cluster_features - self.cluster_centers[cluster_id], 
                axis=1
            )
            representative_idx = cluster_indices[np.argmin(distances)]
            
            # 可视化典型范例
            event = events[representative_idx]
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            
            # 首帧
            axes[0].imshow(event.start_frame)
            axes[0].set_title('Start Frame')
            axes[0].axis('off')
            
            # 末帧
            axes[1].imshow(event.end_frame)
            axes[1].set_title('End Frame')
            axes[1].axis('off')
            
            plt.suptitle(f'Cluster {cluster_id} - Representative Example\n'
                        f'Actions: {event.action_sequence}\n'
                        f'Avg Reward: {event.avg_reward:.4f}', 
                        fontsize=14)
            plt.tight_layout()
            plt.savefig(
                os.path.join(save_dir, f'cluster_{cluster_id}_representative.png'),
                dpi=150
            )
            plt.close()
        
        print(f"聚类可视化已保存到 {save_dir}")
    
    def generate_semantic_labels(self, events: List[SurpriseEvent], 
                                  n_clusters: int = 5) -> Dict[int, str]:
        """
        为每个簇生成语义标签
        基于簇内事件的动作序列和奖励模式
        """
        labels = {}
        
        # 预定义的标签规则
        action_patterns = {
            '物体被推开': [0, 0, 0],  # 连续前进
            '球体滚落': [0, 1, 0],    # 前进-后退-前进
            '堆叠倒塌': [4, 5, 4],    # 抓取-松开-抓取
            '旋转观察': [2, 3, 2],    # 左转-右转-左转
            '接近物体': [0, 0, 4],    # 前进-前进-抓取
        }
        
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(self.cluster_labels == cluster_id)[0]
            
            if len(cluster_indices) == 0:
                labels[cluster_id] = '未知'
                continue
            
            # 统计簇内事件的动作模式
            action_sequences = [events[idx].action_sequence for idx in cluster_indices]
            
            # 计算最常见的动作
            all_actions = [a for seq in action_sequences for a in seq]
            action_counts = {}
            for action in all_actions:
                action_counts[action] = action_counts.get(action, 0) + 1
            
            most_common_action = max(action_counts, key=action_counts.get)
            
            # 根据动作模式分配标签
            if most_common_action == 0:  # 前进
                labels[cluster_id] = '物体被推开'
            elif most_common_action == 4:  # 抓取
                labels[cluster_id] = '尝试抓取物体'
            elif most_common_action in [2, 3]:  # 旋转
                labels[cluster_id] = '旋转观察'
            else:
                labels[cluster_id] = '探索行为'
        
        return labels


class SurpriseEventCollector:
    """惊奇事件收集器（整合所有组件）"""
    
    def __init__(self, world, window_size: int = 20, threshold: float = 0.05):
        self.world = world
        self.agent = world.agent
        
        # 事件检测器
        self.detector = EventDetector(window_size=window_size, threshold=threshold)
        
        # 事件缓冲区
        self.buffer = EventBuffer()
        
        # 聚类器
        self.clusterer = EventClusterer()
        
        # 统计
        self.total_steps = 0
        self.total_events = 0
        
    def collect_events(self, num_steps: int = 5000, save_path: str = './surprise_events.pkl'):
        """
        收集惊奇事件
        使用随机策略探索环境
        """
        print(f"开始收集惊奇事件，共 {num_steps} 步...")
        
        self.buffer.save_path = save_path
        
        # 重置环境
        obs = self.agent.capture_rgb_image()
        position = tuple(self.agent.get_position()[:2])
        
        for step in range(num_steps):
            self.total_steps += 1
            
            # 随机选择动作
            action = random.randint(0, 5)
            
            # 执行动作
            self.agent.execute_action(action)
            
            # 仿真多步
            for _ in range(10):
                self.world.step()
            
            # 获取下一帧
            next_obs = self.agent.capture_rgb_image()
            position = tuple(self.agent.get_position()[:2])
            
            # 计算好奇心奖励（这里用简化的预测误差）
            # 实际应用中应该使用训练好的预测网络
            reward = self._compute_simple_curiosity_reward(obs, next_obs)
            
            # 更新检测器
            event = self.detector.update(next_obs, action, reward, position, step)
            
            if event is not None:
                self.buffer.add_event(event)
                self.total_events += 1
                
                if self.total_events % 100 == 0:
                    print(f"已检测到 {self.total_events} 个惊奇事件（步数: {step}）")
            
            obs = next_obs
            
            # 定期保存
            if step % 1000 == 0 and step > 0:
                self.buffer.save()
        
        # 最终保存
        self.buffer.save()
        print(f"收集完成，共 {self.total_events} 个惊奇事件")
    
    def _compute_simple_curiosity_reward(self, current_frame: np.ndarray, 
                                          next_frame: np.ndarray) -> float:
        """
        简化的好奇心奖励计算
        使用像素级差异作为近似
        """
        diff = np.abs(current_frame.astype(float) - next_frame.astype(float))
        return np.mean(diff) / 255.0
    
    def cluster_and_visualize(self, n_clusters: int = 5, simclr_epochs: int = 50):
        """聚类并可视化"""
        if len(self.buffer) < 500:
            print(f"警告：事件数量不足（{len(self.buffer)}/500），聚类结果可能不准确")
        
        # 训练SimCLR
        self.clusterer.train_simclr(self.buffer.events, epochs=simclr_epochs)
        
        # 聚类
        self.clusterer.cluster_events(self.buffer.events, n_clusters=n_clusters)
        
        # 可视化
        self.clusterer.visualize_clusters(self.buffer.events)
        
        # 生成语义标签
        labels = self.clusterer.generate_semantic_labels(
            self.buffer.events, n_clusters=n_clusters
        )
        
        print("\n=== 簇语义标签 ===")
        for cluster_id, label in labels.items():
            count = np.sum(self.clusterer.cluster_labels == cluster_id)
            print(f"簇 {cluster_id}: {label} ({count} 个事件)")
        
        return labels


def main():
    """主函数"""
    print("=" * 50)
    print("阶段三：提取意外——收集并归类惊奇事件")
    print("=" * 50)
    
    # 导入第一阶段的世界
    from phase1_world_setup import VirtualWorld
    
    # 创建世界（无GUI模式以加速）
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 创建事件收集器
    collector = SurpriseEventCollector(
        world=world,
        window_size=20,
        threshold=0.05
    )
    
    # 收集事件
    collector.collect_events(num_steps=5000)
    
    # 聚类并可视化
    if len(collector.buffer) >= 100:  # 至少有100个事件才进行聚类
        labels = collector.cluster_and_visualize(
            n_clusters=5,
            simclr_epochs=50
        )
    else:
        print(f"事件数量不足（{len(collector.buffer)}），跳过聚类")
    
    # 清理
    world.disconnect()
    
    print("\n阶段三完成！")


if __name__ == "__main__":
    main()
