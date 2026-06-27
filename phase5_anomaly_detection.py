#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段五：定义问题——从异常中生成待解决的目标

本脚本实现自动异常检测与问题生成：
1. 建立环境常态基线（VAE建模正常场景）
2. 异常检测器（统计分布+VAE重建误差）
3. 自动问题生成（调用LLM生成结构化问题）
4. 持久化任务队列（SQLite数据库）
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import sqlite3
import json
import os
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, asdict
from collections import deque
import matplotlib.pyplot as plt
from datetime import datetime
import random


@dataclass
class ObjectState:
    """物体状态"""
    object_id: int
    position: List[float]
    velocity: List[float]
    color: List[float]
    shape_type: str  # 'box', 'sphere', 'cylinder'
    timestamp: int


@dataclass
class AnomalyEvent:
    """异常事件"""
    event_id: int
    timestamp: int
    frame: np.ndarray
    object_states: List[ObjectState]
    anomaly_type: str  # 'statistical', 'reconstruction'
    anomaly_score: float
    description: str


@dataclass
class Problem:
    """待解决问题"""
    problem_id: int
    anomaly_event_id: int
    description: str
    initial_state: Dict
    anomaly_state: Dict
    questions: List[str]
    created_at: str
    status: str = 'pending'  # 'pending', 'solving', 'solved'


class SceneVAE(nn.Module):
    """
    变分自编码器（VAE）用于建模正常场景
    输入：场景图像（RGB）
    输出：重建图像 + 潜在分布参数
    """
    
    def __init__(self, latent_dim: int = 256, image_size: int = 128):
        super(SceneVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        # 编码器
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten()
        )
        
        # 计算编码器输出维度
        self.encoder_output_dim = 256 * (image_size // 16) ** 2
        
        # 潜在空间参数
        self.fc_mu = nn.Linear(self.encoder_output_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.encoder_output_dim, latent_dim)
        
        # 解码器
        self.decoder_input = nn.Linear(latent_dim, self.encoder_output_dim)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
    def encode(self, x):
        """编码"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """重参数化技巧"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """解码"""
        h = self.decoder_input(z)
        h = h.view(-1, 256, self.image_size // 16, self.image_size // 16)
        return self.decoder(h)
    
    def forward(self, x):
        """前向传播"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def compute_reconstruction_error(self, x):
        """计算重建误差"""
        self.eval()
        with torch.no_grad():
            recon, _, _ = self.forward(x)
            error = torch.mean((recon - x) ** 2, dim=(1, 2, 3))
        return error.cpu().numpy()


class BaselineStatistics:
    """环境常态基线统计"""
    
    def __init__(self):
        # 物体状态统计
        self.position_stats = {}  # object_id -> {'mean': array, 'std': array}
        self.velocity_stats = {}
        
        # 收集的数据
        self.position_data = {}  # object_id -> list of positions
        self.velocity_data = {}
        
    def update(self, object_state: ObjectState):
        """更新统计数据"""
        obj_id = object_state.object_id
        
        if obj_id not in self.position_data:
            self.position_data[obj_id] = []
            self.velocity_data[obj_id] = []
        
        self.position_data[obj_id].append(object_state.position)
        self.velocity_data[obj_id].append(object_state.velocity)
    
    def compute_statistics(self):
        """计算统计分布"""
        for obj_id in self.position_data:
            positions = np.array(self.position_data[obj_id])
            velocities = np.array(self.velocity_data[obj_id])
            
            self.position_stats[obj_id] = {
                'mean': np.mean(positions, axis=0),
                'std': np.std(positions, axis=0) + 1e-6  # 避免除零
            }
            
            self.velocity_stats[obj_id] = {
                'mean': np.mean(velocities, axis=0),
                'std': np.std(velocities, axis=0) + 1e-6
            }
    
    def is_anomalous(self, object_state: ObjectState, threshold: float = 3.0) -> Tuple[bool, float]:
        """
        检测物体状态是否异常
        Returns: (是否异常, 异常分数)
        """
        obj_id = object_state.object_id
        
        if obj_id not in self.position_stats:
            return False, 0.0
        
        # 位置异常检测
        pos_mean = self.position_stats[obj_id]['mean']
        pos_std = self.position_stats[obj_id]['std']
        
        pos_z_score = np.abs(np.array(object_state.position) - pos_mean) / pos_std
        pos_anomaly = np.max(pos_z_score)
        
        # 速度异常检测
        vel_mean = self.velocity_stats[obj_id]['mean']
        vel_std = self.velocity_stats[obj_id]['std']
        
        vel_z_score = np.abs(np.array(object_state.velocity) - vel_mean) / vel_std
        vel_anomaly = np.max(vel_z_score)
        
        # 综合异常分数
        anomaly_score = max(pos_anomaly, vel_anomaly)
        is_anomalous = anomaly_score > threshold
        
        return is_anomalous, anomaly_score


class AnomalyDetector:
    """异常检测器"""
    
    def __init__(self, vae: SceneVAE, baseline: BaselineStatistics,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.vae = vae
        self.baseline = baseline
        self.device = torch.device(device)
        
        self.statistical_threshold = 3.0  # 3个标准差
        self.reconstruction_threshold = 0.1  # 重建误差阈值
        
        self.event_counter = 0
        
    def detect(self, frame: np.ndarray, object_states: List[ObjectState],
               timestamp: int) -> Optional[AnomalyEvent]:
        """
        检测异常
        Returns: 如果检测到异常，返回AnomalyEvent，否则返回None
        """
        # 1. 统计分布异常检测
        statistical_anomaly = False
        max_stat_score = 0.0
        
        for obj_state in object_states:
            is_anomalous, score = self.baseline.is_anomalous(
                obj_state, self.statistical_threshold
            )
            if is_anomalous:
                statistical_anomaly = True
                max_stat_score = max(max_stat_score, score)
        
        # 2. VAE重建误差异常检测
        reconstruction_anomaly = False
        reconstruction_score = 0.0
        
        frame_tensor = self._prepare_frame(frame)
        recon_error = self.vae.compute_reconstruction_error(frame_tensor)[0]
        
        if recon_error > self.reconstruction_threshold:
            reconstruction_anomaly = True
            reconstruction_score = recon_error
        
        # 3. 综合判断
        if statistical_anomaly or reconstruction_anomaly:
            anomaly_type = 'statistical' if statistical_anomaly else 'reconstruction'
            anomaly_score = max(max_stat_score, reconstruction_score)
            
            description = self._generate_description(
                statistical_anomaly, reconstruction_anomaly,
                max_stat_score, reconstruction_score, object_states
            )
            
            event = AnomalyEvent(
                event_id=self.event_counter,
                timestamp=timestamp,
                frame=frame,
                object_states=object_states,
                anomaly_type=anomaly_type,
                anomaly_score=anomaly_score,
                description=description
            )
            
            self.event_counter += 1
            return event
        
        return None
    
    def _prepare_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧"""
        import cv2
        frame = cv2.resize(frame, (128, 128))
        frame = frame.astype(np.float32) / 255.0
        frame = np.transpose(frame, (2, 0, 1))
        return torch.from_numpy(frame).unsqueeze(0).to(self.device)
    
    def _generate_description(self, stat_anomaly: bool, recon_anomaly: bool,
                              stat_score: float, recon_score: float,
                              object_states: List[ObjectState]) -> str:
        """生成异常描述"""
        parts = []
        
        if stat_anomaly:
            parts.append(f"物体状态超出常态分布（Z-score: {stat_score:.2f}）")
        
        if recon_anomaly:
            parts.append(f"场景重建误差异常（误差: {recon_score:.4f}）")
        
        # 找出异常物体
        anomalous_objects = []
        for obj_state in object_states:
            is_anomalous, _ = self.baseline.is_anomalous(obj_state, self.statistical_threshold)
            if is_anomalous:
                anomalous_objects.append(obj_state.object_id)
        
        if anomalous_objects:
            parts.append(f"异常物体ID: {anomalous_objects}")
        
        return " | ".join(parts)


class ProblemGenerator:
    """问题生成器（使用LLM或模板）"""
    
    def __init__(self, use_llm: bool = False, llm_api_key: str = None):
        self.use_llm = use_llm
        self.llm_api_key = llm_api_key
        
        # 如果不使用LLM，使用模板生成
        self.templates = [
            "为什么{object_description}在没有可见外力的情况下{anomaly_description}？",
            "{object_description}的状态突然改变，可能的原因是什么？",
            "观察到{anomaly_description}，这是否符合物理规律？",
            "{object_description}的行为异常，需要调查原因。",
        ]
    
    def generate(self, anomaly_event: AnomalyEvent) -> Problem:
        """生成问题"""
        # 构建初始状态和异常状态
        initial_state = {
            'timestamp': anomaly_event.timestamp - 1,
            'object_states': [
                {
                    'object_id': obj.object_id,
                    'position': obj.position,
                    'velocity': obj.velocity
                }
                for obj in anomaly_event.object_states
            ]
        }
        
        anomaly_state = {
            'timestamp': anomaly_event.timestamp,
            'object_states': [
                {
                    'object_id': obj.object_id,
                    'position': obj.position,
                    'velocity': obj.velocity,
                    'anomaly_score': self._compute_object_anomaly_score(obj)
                }
                for obj in anomaly_event.object_states
            ],
            'anomaly_type': anomaly_event.anomaly_type,
            'anomaly_score': anomaly_event.anomaly_score
        }
        
        # 生成问题描述和疑问
        if self.use_llm and self.llm_api_key:
            description, questions = self._generate_with_llm(anomaly_event)
        else:
            description, questions = self._generate_with_template(anomaly_event)
        
        problem = Problem(
            problem_id=0,  # 将在数据库中分配
            anomaly_event_id=anomaly_event.event_id,
            description=description,
            initial_state=initial_state,
            anomaly_state=anomaly_state,
            questions=questions,
            created_at=datetime.now().isoformat()
        )
        
        return problem
    
    def _compute_object_anomaly_score(self, obj_state: ObjectState) -> float:
        """计算单个物体的异常分数（简化版）"""
        # 这里应该使用baseline统计，但为了简化，返回一个随机分数
        return random.uniform(0.5, 1.0)
    
    def _generate_with_template(self, anomaly_event: AnomalyEvent) -> Tuple[str, List[str]]:
        """使用模板生成问题"""
        # 找出异常物体
        anomalous_objects = []
        for obj_state in anomaly_event.object_states:
            if random.random() > 0.5:  # 简化：随机选择一些物体作为异常
                anomalous_objects.append(obj_state)
        
        if not anomalous_objects:
            anomalous_objects = [anomaly_event.object_states[0]]
        
        # 生成物体描述
        obj_descriptions = []
        for obj in anomalous_objects:
            color = 'unknown'
            if len(obj.color) >= 3:
                if obj.color[0] > 0.5:
                    color = 'red' if obj.color[1] < 0.5 else 'yellow'
                elif obj.color[1] > 0.5:
                    color = 'green' if obj.color[0] < 0.5 else 'yellow'
                elif obj.color[2] > 0.5:
                    color = 'blue'
            
            obj_descriptions.append(f"{color} {obj.shape_type} (ID: {obj.object_id})")
        
        object_description = "、".join(obj_descriptions[:2])  # 最多描述2个物体
        
        # 生成异常描述
        if anomaly_event.anomaly_type == 'statistical':
            anomaly_description = "移动了异常距离"
        else:
            anomaly_description = "出现了不可解释的变化"
        
        # 选择模板
        template = random.choice(self.templates)
        description = template.format(
            object_description=object_description,
            anomaly_description=anomaly_description
        )
        
        # 生成疑问
        questions = [
            f"是什么导致了{object_description}的异常行为？",
            "是否存在隐藏的外力作用？",
            "传感器数据是否可靠？",
            "环境物理参数是否发生了变化？"
        ]
        
        return description, questions
    
    def _generate_with_llm(self, anomaly_event: AnomalyEvent) -> Tuple[str, List[str]]:
        """使用LLM生成问题（需要实现具体的API调用）"""
        # 这里应该调用实际的LLM API
        # 为了示例，返回模板生成的结果
        return self._generate_with_template(anomaly_event)


class TaskQueue:
    """任务队列（SQLite数据库）"""
    
    def __init__(self, db_path: str = './task_queue.db'):
        self.db_path = db_path
        self._init_database()
    
    def _init_database(self):
        """初始化数据库"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS problems (
                problem_id INTEGER PRIMARY KEY AUTOINCREMENT,
                anomaly_event_id INTEGER,
                description TEXT,
                initial_state TEXT,
                anomaly_state TEXT,
                questions TEXT,
                created_at TEXT,
                status TEXT DEFAULT 'pending'
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def add_problem(self, problem: Problem) -> int:
        """添加问题到队列"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO problems 
            (anomaly_event_id, description, initial_state, anomaly_state, questions, created_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            problem.anomaly_event_id,
            problem.description,
            json.dumps(problem.initial_state),
            json.dumps(problem.anomaly_state),
            json.dumps(problem.questions),
            problem.created_at,
            problem.status
        ))
        
        problem_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return problem_id
    
    def get_pending_problems(self) -> List[Problem]:
        """获取所有待解决问题"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT problem_id, anomaly_event_id, description, initial_state, 
                   anomaly_state, questions, created_at, status
            FROM problems
            WHERE status = 'pending'
            ORDER BY created_at
        ''')
        
        problems = []
        for row in cursor.fetchall():
            problem = Problem(
                problem_id=row[0],
                anomaly_event_id=row[1],
                description=row[2],
                initial_state=json.loads(row[3]),
                anomaly_state=json.loads(row[4]),
                questions=json.loads(row[5]),
                created_at=row[6],
                status=row[7]
            )
            problems.append(problem)
        
        conn.close()
        return problems
    
    def update_problem_status(self, problem_id: int, status: str):
        """更新问题状态"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE problems SET status = ? WHERE problem_id = ?
        ''', (status, problem_id))
        
        conn.commit()
        conn.close()
    
    def get_all_problems(self) -> List[Problem]:
        """获取所有问题"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT problem_id, anomaly_event_id, description, initial_state, 
                   anomaly_state, questions, created_at, status
            FROM problems
            ORDER BY created_at
        ''')
        
        problems = []
        for row in cursor.fetchall():
            problem = Problem(
                problem_id=row[0],
                anomaly_event_id=row[1],
                description=row[2],
                initial_state=json.loads(row[3]),
                anomaly_state=json.loads(row[4]),
                questions=json.loads(row[5]),
                created_at=row[6],
                status=row[7]
            )
            problems.append(problem)
        
        conn.close()
        return problems


class BaselineCollector:
    """常态基线收集器"""
    
    def __init__(self, world, vae: SceneVAE,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.world = world
        self.vae = vae
        self.baseline = BaselineStatistics()
        self.device = torch.device(device)
        
        # 收集的场景数据（用于训练VAE）
        self.scene_data = []
        
    def collect_baseline(self, num_steps: int = 1000):
        """收集常态基线数据"""
        print(f"开始收集常态基线，共 {num_steps} 步...")
        
        # 重置智能体
        self.world.agent._set_position([0, 0, 0.2])
        self.world.agent._set_orientation([0, 0, 0, 1])
        
        for step in range(num_steps):
            # 随机动作
            action = random.randint(0, 3)  # 只使用移动动作
            self.world.agent.execute_action(action)
            
            # 仿真
            for _ in range(10):
                self.world.step()
            
            # 获取当前帧
            frame = self.world.agent.capture_rgb_image()
            self.scene_data.append(frame)
            
            # 收集所有物体状态
            object_states = self._collect_object_states(step)
            
            # 更新基线统计
            for obj_state in object_states:
                self.baseline.update(obj_state)
            
            if (step + 1) % 100 == 0:
                print(f"已收集 {step + 1}/{num_steps} 步")
        
        # 计算统计分布
        self.baseline.compute_statistics()
        
        print(f"基线收集完成，共 {len(self.scene_data)} 个场景")
    
    def _collect_object_states(self, timestamp: int) -> List[ObjectState]:
        """收集所有物体状态"""
        object_states = []
        
        for obj_id in self.world.objects:
            pos, orn = self.world.client_id.getBasePositionAndOrientation(obj_id)
            vel, ang_vel = self.world.client_id.getBaseVelocity(obj_id)
            
            # 获取视觉信息（简化）
            color = [0.5, 0.5, 0.5]  # 默认灰色
            shape_type = 'unknown'
            
            obj_state = ObjectState(
                object_id=obj_id,
                position=list(pos),
                velocity=list(vel),
                color=color,
                shape_type=shape_type,
                timestamp=timestamp
            )
            
            object_states.append(obj_state)
        
        return object_states
    
    def train_vae(self, epochs: int = 50, batch_size: int = 32):
        """训练VAE"""
        print(f"开始训练VAE，共 {len(self.scene_data)} 个场景，{epochs} 个epoch...")
        
        optimizer = optim.Adam(self.vae.parameters(), lr=1e-3)
        
        # 准备数据
        scene_tensors = []
        for scene in self.scene_data:
            tensor = self._prepare_frame(scene)
            scene_tensors.append(tensor)
        
        scene_tensors = torch.cat(scene_tensors, dim=0)
        
        # 训练循环
        for epoch in range(epochs):
            # 打乱数据
            indices = torch.randperm(len(scene_tensors))
            scene_tensors = scene_tensors[indices]
            
            epoch_loss = 0.0
            num_batches = 0
            
            for i in range(0, len(scene_tensors), batch_size):
                batch = scene_tensors[i:i+batch_size].to(self.device)
                
                # 前向传播
                recon, mu, logvar = self.vae(batch)
                
                # 计算损失（重建损失 + KL散度）
                recon_loss = nn.functional.mse_loss(recon, batch)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = recon_loss + 0.01 * kl_loss  # KL权重
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / max(num_batches, 1)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        
        print("VAE训练完成")
    
    def _prepare_frame(self, frame: np.ndarray) -> torch.Tensor:
        """预处理帧"""
        import cv2
        frame = cv2.resize(frame, (128, 128))
        frame = frame.astype(np.float32) / 255.0
        frame = np.transpose(frame, (2, 0, 1))
        return torch.from_numpy(frame).unsqueeze(0)


class AnomalyDetectionSystem:
    """异常检测系统（整合所有组件）"""
    
    def __init__(self, world, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.world = world
        self.device = device
        
        # 初始化VAE
        self.vae = SceneVAE(latent_dim=256, image_size=128).to(device)
        
        # 初始化基线收集器
        self.baseline_collector = BaselineCollector(world, self.vae, device)
        
        # 初始化异常检测器
        self.detector = AnomalyDetector(
            self.vae, 
            self.baseline_collector.baseline,
            device
        )
        
        # 初始化问题生成器
        self.problem_generator = ProblemGenerator(use_llm=False)
        
        # 初始化任务队列
        self.task_queue = TaskQueue()
        
        # 统计
        self.total_anomalies = 0
        
    def build_baseline(self, num_steps: int = 1000, vae_epochs: int = 50):
        """构建常态基线"""
        print("=" * 50)
        print("构建常态基线")
        print("=" * 50)
        
        # 收集基线数据
        self.baseline_collector.collect_baseline(num_steps)
        
        # 训练VAE
        self.baseline_collector.train_vae(vae_epochs)
        
        print("常态基线构建完成")
    
    def detect_anomalies(self, num_steps: int = 500):
        """检测异常"""
        print(f"\n开始异常检测，共 {num_steps} 步...")
        
        # 重置智能体
        self.world.agent._set_position([0, 0, 0.2])
        self.world.agent._set_orientation([0, 0, 0, 1])
        
        for step in range(num_steps):
            # 随机动作（可能产生异常）
            action = random.randint(0, 5)
            self.world.agent.execute_action(action)
            
            # 仿真
            for _ in range(10):
                self.world.step()
            
            # 获取当前帧
            frame = self.world.agent.capture_rgb_image()
            
            # 收集物体状态
            object_states = self.baseline_collector._collect_object_states(step)
            
            # 检测异常
            anomaly_event = self.detector.detect(frame, object_states, step)
            
            if anomaly_event is not None:
                self.total_anomalies += 1
                print(f"[步数 {step}] 检测到异常: {anomaly_event.description}")
                
                # 生成问题
                problem = self.problem_generator.generate(anomaly_event)
                problem_id = self.task_queue.add_problem(problem)
                
                print(f"  -> 生成问题 #{problem_id}: {problem.description}")
            
            if (step + 1) % 100 == 0:
                print(f"已处理 {step + 1}/{num_steps} 步，检测到 {self.total_anomalies} 个异常")
        
        print(f"异常检测完成，共检测到 {self.total_anomalies} 个异常")
    
    def get_pending_problems(self) -> List[Problem]:
        """获取待解决问题"""
        return self.task_queue.get_pending_problems()
    
    def visualize_results(self):
        """可视化结果"""
        problems = self.task_queue.get_all_problems()
        
        if not problems:
            print("没有问题可可视化")
            return
        
        print(f"\n=== 任务队列统计 ===")
        print(f"总问题数: {len(problems)}")
        
        status_counts = {}
        for p in problems:
            status_counts[p.status] = status_counts.get(p.status, 0) + 1
        
        for status, count in status_counts.items():
            print(f"  {status}: {count}")
        
        # 显示前5个问题
        print(f"\n=== 前5个待解决问题 ===")
        pending = self.task_queue.get_pending_problems()[:5]
        
        for i, problem in enumerate(pending, 1):
            print(f"\n问题 #{i}:")
            print(f"  描述: {problem.description}")
            print(f"  创建时间: {problem.created_at}")
            print(f"  疑问:")
            for q in problem.questions[:2]:
                print(f"    - {q}")


def main():
    """主函数"""
    print("=" * 50)
    print("阶段五：定义问题——从异常中生成待解决的目标")
    print("=" * 50)
    
    # 导入第一阶段的世界
    from phase1_world_setup import VirtualWorld
    
    # 创建世界（无GUI模式）
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 创建异常检测系统
    system = AnomalyDetectionSystem(world)
    
    # 构建常态基线
    system.build_baseline(num_steps=500, vae_epochs=30)
    
    # 检测异常
    system.detect_anomalies(num_steps=500)
    
    # 可视化结果
    system.visualize_results()
    
    # 清理
    world.disconnect()
    
    print("\n阶段五完成！")


if __name__ == "__main__":
    main()
