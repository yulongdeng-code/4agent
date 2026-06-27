#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段六：自主推演解决——假设生成与实验验证

本脚本实现"假设生成→实验设计→验证→知识沉淀"闭环：
1. 对每个问题生成3-5个可验证的因果假设
2. 使用MPC推演引擎设计干预实验
3. 在PyBullet中执行实验，更新假设置信度
4. 将高置信度假设存入知识图谱，生成发现报告
"""

import torch
import torch.nn as nn
import numpy as np
import json
import sqlite3
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict
import random
from datetime import datetime


@dataclass
class Hypothesis:
    """因果假设"""
    hypothesis_id: int
    problem_id: int
    description: str
    hypothesis_type: str  # 'collision', 'sensor_fault', 'physics_change', 'hidden_force'
    confidence: float = 0.5  # 初始置信度
    predicted_outcome: Optional[Dict] = None
    experimental_result: Optional[Dict] = None
    verified: bool = False
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class Experiment:
    """干预实验"""
    experiment_id: int
    hypothesis_id: int
    problem_id: int
    description: str
    action_sequence: List[int]
    expected_outcome: Dict
    actual_outcome: Optional[Dict] = None
    success: bool = False
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class KnowledgeEntry:
    """知识图谱条目"""
    entry_id: int
    event_pattern: str
    causal_explanation: str
    confidence: float
    evidence_count: int
    created_at: str
    last_updated: str
    
    def to_dict(self) -> Dict:
        return asdict(self)


class HypothesisGenerator:
    """假设生成器"""
    
    def __init__(self, use_llm: bool = False, llm_api_key: str = None):
        self.use_llm = use_llm
        self.llm_api_key = llm_api_key
        
        # 假设模板
        self.hypothesis_templates = {
            'collision': [
                "物体被其他不可见的物体碰撞",
                "智能体自身在移动时意外触碰了物体",
                "多个物体之间发生了连锁碰撞",
            ],
            'sensor_fault': [
                "RGB摄像头存在噪声或校准偏差",
                "深度传感器在特定区域产生错误读数",
                "光照变化导致颜色识别错误",
            ],
            'physics_change': [
                "地面摩擦系数发生了局部变化",
                "重力参数在某些区域不同",
                "物体的质量或弹性系数与预期不符",
            ],
            'hidden_force': [
                "存在未建模的外力（如风力、磁力）",
                "物体之间的粘附力导致异常运动",
                "环境振动传递到了物体上",
            ],
        }
        
        self.hypothesis_counter = 0
    
    def generate(self, problem: Dict, num_hypotheses: int = 3) -> List[Hypothesis]:
        """为问题生成假设"""
        hypotheses = []
        
        # 从每个类别中选择一个假设
        hypothesis_types = list(self.hypothesis_templates.keys())
        selected_types = random.sample(hypothesis_types, min(num_hypotheses, len(hypothesis_types)))
        
        for hyp_type in selected_types:
            template = random.choice(self.hypothesis_templates[hyp_type])
            
            hypothesis = Hypothesis(
                hypothesis_id=self.hypothesis_counter,
                problem_id=problem['problem_id'],
                description=template,
                hypothesis_type=hyp_type,
                confidence=0.5,  # 初始置信度
                predicted_outcome=None,
                experimental_result=None,
                verified=False
            )
            
            hypotheses.append(hypothesis)
            self.hypothesis_counter += 1
        
        return hypotheses


class ExperimentDesigner:
    """实验设计器"""
    
    def __init__(self):
        self.experiment_counter = 0
        
        # 实验模板：针对不同类型的假设设计不同的实验
        self.experiment_templates = {
            'collision': {
                'description': '验证碰撞假设：检查物体周围是否有其他物体在异常时间点与之接触',
                'action_sequence': [
                    # 后退观察
                    1, 1,  # 后退两步
                    2, 3,  # 左右转观察
                    0, 0,  # 前进接近
                ],
                'expected_outcome': {
                    'should_detect_contact': True,
                    'nearby_objects': 'should_find_objects_in_proximity'
                }
            },
            'sensor_fault': {
                'description': '验证传感器故障假设：后退2米再重新靠近观察',
                'action_sequence': [
                    1, 1, 1, 1, 1,  # 后退5步
                    2, 2,  # 左转
                    0, 0, 0, 0, 0,  # 前进5步
                    3, 3,  # 右转回原方向
                ],
                'expected_outcome': {
                    'reading_consistency': 'should_be_consistent_from_different_distances'
                }
            },
            'physics_change': {
                'description': '验证物理参数变化假设：在不同位置重复相同动作，观察结果差异',
                'action_sequence': [
                    0, 0, 0,  # 前进3步到新位置
                    4, 5,  # 抓取并释放
                    1, 1, 1,  # 后退3步
                    0, 0, 0,  # 再前进3步
                    4, 5,  # 再次抓取释放
                ],
                'expected_outcome': {
                    'behavior_consistency': 'should_be_same_at_different_locations'
                }
            },
            'hidden_force': {
                'description': '验证隐藏外力假设：在物体静止时从远处观察其是否自发运动',
                'action_sequence': [
                    1, 1, 1,  # 后退3步
                    2,  # 左转
                    0, 0,  # 前进2步
                    3,  # 右转
                    # 静止观察10步（不执行动作）
                ],
                'expected_outcome': {
                    'spontaneous_motion': 'should_not_observe_motion_without_interaction'
                }
            }
        }
    
    def design(self, hypothesis: Hypothesis, problem: Dict) -> Experiment:
        """为假设设计实验"""
        hyp_type = hypothesis.hypothesis_type
        
        if hyp_type in self.experiment_templates:
            template = self.experiment_templates[hyp_type]
        else:
            # 默认实验
            template = {
                'description': '通用验证实验：观察物体在不同条件下的行为',
                'action_sequence': [0, 1, 2, 3, 4, 5],
                'expected_outcome': {'behavior': 'normal'}
            }
        
        experiment = Experiment(
            experiment_id=self.experiment_counter,
            hypothesis_id=hypothesis.hypothesis_id,
            problem_id=hypothesis.problem_id,
            description=template['description'],
            action_sequence=template['action_sequence'],
            expected_outcome=template['expected_outcome'],
            actual_outcome=None,
            success=False
        )
        
        self.experiment_counter += 1
        
        return experiment


class ExperimentExecutor:
    """实验执行器"""
    
    def __init__(self, world, agent):
        self.world = world
        self.agent = agent
        
        # 记录实验前后的状态
        self.before_state = None
        self.after_state = None
    
    def execute(self, experiment: Experiment) -> Dict:
        """执行实验并收集结果"""
        # 记录初始状态
        initial_frame = self.agent.capture_rgb_image()
        initial_position = self.agent.get_position()
        initial_orientation = self.agent.get_orientation()
        
        # 执行动作序列
        frames = [initial_frame]
        positions = [initial_position]
        
        for action in experiment.action_sequence:
            self.agent.execute_action(action)
            
            # 仿真多步
            for _ in range(10):
                self.world.step()
            
            # 记录状态
            frame = self.agent.capture_rgb_image()
            position = self.agent.get_position()
            
            frames.append(frame)
            positions.append(position)
        
        # 获取最终状态
        final_frame = frames[-1]
        final_position = positions[-1]
        
        # 分析结果
        result = self._analyze_result(
            initial_frame, final_frame,
            initial_position, final_position,
            frames, positions
        )
        
        experiment.actual_outcome = result
        
        return result
    
    def _analyze_result(self, initial_frame: np.ndarray, final_frame: np.ndarray,
                        initial_pos: List[float], final_pos: List[float],
                        frames: List[np.ndarray], positions: List[List[float]]) -> Dict:
        """分析实验结果"""
        # 计算位移
        displacement = np.linalg.norm(np.array(final_pos) - np.array(initial_pos))
        
        # 计算视觉变化
        frame_diff = np.mean(np.abs(final_frame.astype(float) - initial_frame.astype(float))) / 255.0
        
        # 检测运动事件
        motion_detected = self._detect_motion(frames)
        
        # 检测接触事件
        contact_detected = self._detect_contacts(positions)
        
        result = {
            'displacement': float(displacement),
            'visual_change': float(frame_diff),
            'motion_detected': motion_detected,
            'contact_detected': contact_detected,
            'final_position': final_pos,
            'num_frames': len(frames)
        }
        
        return result
    
    def _detect_motion(self, frames: List[np.ndarray]) -> bool:
        """检测是否有显著运动"""
        if len(frames) < 2:
            return False
        
        # 计算相邻帧之间的差异
        diffs = []
        for i in range(len(frames) - 1):
            diff = np.mean(np.abs(frames[i+1].astype(float) - frames[i].astype(float))) / 255.0
            diffs.append(diff)
        
        # 如果平均差异超过阈值，认为有运动
        avg_diff = np.mean(diffs)
        return avg_diff > 0.05
    
    def _detect_contacts(self, positions: List[List[float]]) -> bool:
        """检测是否有接触事件"""
        if len(positions) < 2:
            return False
        
        # 计算位置变化
        displacements = []
        for i in range(len(positions) - 1):
            disp = np.linalg.norm(np.array(positions[i+1]) - np.array(positions[i]))
            displacements.append(disp)
        
        # 如果位移突然变化，可能发生了接触
        max_disp = max(displacements) if displacements else 0
        return max_disp > 0.3  # 阈值：0.3米


class ConfidenceUpdater:
    """置信度更新器"""
    
    def __init__(self):
        # 不同类型假设的证据权重
        self.evidence_weights = {
            'collision': {
                'contact_detected': 0.3,
                'motion_detected': 0.2,
                'visual_change': 0.1
            },
            'sensor_fault': {
                'inconsistent_readings': 0.4,
                'motion_detected': -0.2  # 负证据
            },
            'physics_change': {
                'inconsistent_behavior': 0.3,
                'location_dependent': 0.3
            },
            'hidden_force': {
                'spontaneous_motion': 0.4,
                'no_contact': 0.2
            }
        }
    
    def update(self, hypothesis: Hypothesis, experiment: Experiment) -> float:
        """根据实验结果更新假设置信度"""
        if experiment.actual_outcome is None:
            return hypothesis.confidence
        
        result = experiment.actual_outcome
        hyp_type = hypothesis.hypothesis_type
        
        # 计算证据分数
        evidence_score = 0.0
        
        if hyp_type in self.evidence_weights:
            weights = self.evidence_weights[hyp_type]
            
            if hyp_type == 'collision':
                if result.get('contact_detected', False):
                    evidence_score += weights.get('contact_detected', 0)
                if result.get('motion_detected', False):
                    evidence_score += weights.get('motion_detected', 0)
                evidence_score += weights.get('visual_change', 0) * result.get('visual_change', 0)
            
            elif hyp_type == 'sensor_fault':
                # 如果从不同距离观察结果一致，则降低置信度
                if not result.get('motion_detected', True):
                    evidence_score += weights.get('inconsistent_readings', 0)
            
            elif hyp_type == 'physics_change':
                # 检查行为是否一致
                if result.get('displacement', 0) > 0.1:
                    evidence_score += weights.get('inconsistent_behavior', 0)
            
            elif hyp_type == 'hidden_force':
                if result.get('motion_detected', False) and not result.get('contact_detected', True):
                    evidence_score += weights.get('spontaneous_motion', 0)
                    evidence_score += weights.get('no_contact', 0)
        
        # 更新置信度（使用贝叶斯更新简化版）
        old_confidence = hypothesis.confidence
        new_confidence = old_confidence + evidence_score * (1 - old_confidence)
        new_confidence = np.clip(new_confidence, 0.0, 1.0)
        
        hypothesis.confidence = float(new_confidence)
        hypothesis.experimental_result = result
        
        # 如果置信度超过阈值，标记为已验证
        if new_confidence > 0.9:
            hypothesis.verified = True
        
        return new_confidence


class KnowledgeGraph:
    """知识图谱（JSON存储）"""
    
    def __init__(self, db_path: str = './knowledge_graph.json'):
        self.db_path = db_path
        self.entries = []
        self.entry_counter = 0
        self._load()
    
    def _load(self):
        """加载知识图谱"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.entries = [KnowledgeEntry(**entry) for entry in data]
                self.entry_counter = len(self.entries)
    
    def _save(self):
        """保存知识图谱"""
        data = [entry.to_dict() for entry in self.entries]
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def add_entry(self, event_pattern: str, causal_explanation: str,
                  confidence: float) -> KnowledgeEntry:
        """添加知识条目"""
        now = datetime.now().isoformat()
        
        entry = KnowledgeEntry(
            entry_id=self.entry_counter,
            event_pattern=event_pattern,
            causal_explanation=causal_explanation,
            confidence=confidence,
            evidence_count=1,
            created_at=now,
            last_updated=now
        )
        
        self.entries.append(entry)
        self.entry_counter += 1
        self._save()
        
        return entry
    
    def update_entry(self, entry_id: int, confidence: float):
        """更新知识条目"""
        for entry in self.entries:
            if entry.entry_id == entry_id:
                entry.confidence = confidence
                entry.evidence_count += 1
                entry.last_updated = datetime.now().isoformat()
                self._save()
                break
    
    def query(self, event_pattern: str) -> Optional[KnowledgeEntry]:
        """查询相似的知识条目"""
        # 简单的字符串匹配
        for entry in self.entries:
            if event_pattern in entry.event_pattern or entry.event_pattern in event_pattern:
                return entry
        return None


class DiscoveryReporter:
    """发现报告生成器"""
    
    def generate_report(self, problem: Dict, hypothesis: Hypothesis,
                       experiment: Experiment) -> str:
        """生成发现报告"""
        report = f"""
发现报告
========

问题描述:
{problem.get('description', '未知问题')}

观察到的异常:
{problem.get('anomaly_state', {}).get('anomaly_type', '未知类型')}异常
异常分数: {problem.get('anomaly_state', {}).get('anomaly_score', 0):.4f}

生成的假设:
{hypothesis.description}
假设类型: {hypothesis.hypothesis_type}
初始置信度: {hypothesis.confidence:.2f}

设计的实验:
{experiment.description}
动作序列: {experiment.action_sequence}

验证结果:
"""
        
        if experiment.actual_outcome:
            result = experiment.actual_outcome
            report += f"""
- 位移: {result.get('displacement', 0):.4f} 米
- 视觉变化: {result.get('visual_change', 0):.4f}
- 检测到运动: {'是' if result.get('motion_detected', False) else '否'}
- 检测到接触: {'是' if result.get('contact_detected', False) else '否'}
"""
        
        report += f"""
最终结论:
假设置信度更新为: {hypothesis.confidence:.2f}
假设状态: {'已验证' if hypothesis.verified else '待进一步验证'}

"""
        
        if hypothesis.verified:
            report += f"""
知识沉淀:
该发现已存入知识图谱。
事件模式: {problem.get('description', '未知')}
因果解释: {hypothesis.description}
置信度: {hypothesis.confidence:.2f}
"""
        
        return report


class AutonomousReasoningSystem:
    """自主推演系统（整合所有组件）"""
    
    def __init__(self, world, agent, task_queue_db: str = './task_queue.db'):
        self.world = world
        self.agent = agent
        
        # 初始化组件
        self.hypothesis_generator = HypothesisGenerator(use_llm=False)
        self.experiment_designer = ExperimentDesigner()
        self.experiment_executor = ExperimentExecutor(world, agent)
        self.confidence_updater = ConfidenceUpdater()
        self.knowledge_graph = KnowledgeGraph()
        self.reporter = DiscoveryReporter()
        
        # 连接任务队列
        self.task_queue_db = task_queue_db
        
        # 统计
        self.total_problems_solved = 0
        self.total_experiments_run = 0
    
    def _load_pending_problems(self) -> List[Dict]:
        """从任务队列加载待解决问题"""
        conn = sqlite3.connect(self.task_queue_db)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT problem_id, anomaly_event_id, description, initial_state, 
                   anomaly_state, questions, created_at, status
            FROM problems
            WHERE status = 'pending'
            ORDER BY created_at
            LIMIT 10
        ''')
        
        problems = []
        for row in cursor.fetchall():
            problem = {
                'problem_id': row[0],
                'anomaly_event_id': row[1],
                'description': row[2],
                'initial_state': json.loads(row[3]),
                'anomaly_state': json.loads(row[4]),
                'questions': json.loads(row[5]),
                'created_at': row[6],
                'status': row[7]
            }
            problems.append(problem)
        
        conn.close()
        return problems
    
    def _update_problem_status(self, problem_id: int, status: str):
        """更新问题状态"""
        conn = sqlite3.connect(self.task_queue_db)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE problems SET status = ? WHERE problem_id = ?
        ''', (status, problem_id))
        
        conn.commit()
        conn.close()
    
    def solve_problem(self, problem: Dict) -> Optional[KnowledgeEntry]:
        """解决单个问题"""
        print(f"\n解决问题 #{problem['problem_id']}: {problem['description']}")
        
        # 1. 生成假设
        hypotheses = self.hypothesis_generator.generate(problem, num_hypotheses=3)
        print(f"  生成了 {len(hypotheses)} 个假设")
        
        best_hypothesis = None
        best_confidence = 0.0
        
        # 2. 对每个假设进行实验验证
        for hypothesis in hypotheses:
            print(f"\n  验证假设: {hypothesis.description}")
            
            # 设计实验
            experiment = self.experiment_designer.design(hypothesis, problem)
            print(f"    实验设计: {experiment.description}")
            
            # 重置智能体位置到初始状态
            self.agent._set_position([0, 0, 0.2])
            self.agent._set_orientation([0, 0, 0, 1])
            for _ in range(10):
                self.world.step()
            
            # 执行实验
            result = self.experiment_executor.execute(experiment)
            self.total_experiments_run += 1
            
            # 更新置信度
            new_confidence = self.confidence_updater.update(hypothesis, experiment)
            print(f"    置信度更新: {new_confidence:.2f}")
            
            # 跟踪最佳假设
            if new_confidence > best_confidence:
                best_confidence = new_confidence
                best_hypothesis = hypothesis
        
        # 3. 如果最佳假设置信度超过阈值，存入知识图谱
        knowledge_entry = None
        if best_hypothesis and best_hypothesis.verified:
            print(f"\n  假设已验证！存入知识图谱...")
            
            # 检查是否已有相似知识
            existing_entry = self.knowledge_graph.query(problem['description'])
            
            if existing_entry:
                # 更新现有条目
                self.knowledge_graph.update_entry(
                    existing_entry.entry_id,
                    best_hypothesis.confidence
                )
                knowledge_entry = existing_entry
            else:
                # 添加新条目
                knowledge_entry = self.knowledge_graph.add_entry(
                    event_pattern=problem['description'],
                    causal_explanation=best_hypothesis.description,
                    confidence=best_hypothesis.confidence
                )
            
            # 更新问题状态
            self._update_problem_status(problem['problem_id'], 'solved')
            self.total_problems_solved += 1
        
        # 4. 生成发现报告
        if best_hypothesis:
            # 创建一个虚拟实验对象用于报告生成
            class ExpObj:
                def __init__(self, desc, action_seq, actual_outcome):
                    self.description = desc
                    self.action_sequence = action_seq
                    self.actual_outcome = actual_outcome
            
            exp_obj = ExpObj(
                "最佳实验",
                [],
                best_hypothesis.experimental_result
            )
            
            report = self.reporter.generate_report(problem, best_hypothesis, exp_obj)
            print(report)
            
            # 保存报告
            report_path = f'./reports/problem_{problem["problem_id"]}_report.txt'
            os.makedirs('./reports', exist_ok=True)
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report)
            print(f"  报告已保存到: {report_path}")
        
        return knowledge_entry
    
    def run(self, max_problems: int = 10):
        """运行自主推演系统"""
        print("=" * 50)
        print("开始自主推演")
        print("=" * 50)
        
        # 加载待解决问题
        problems = self._load_pending_problems()
        
        if not problems:
            print("没有待解决的问题")
            return
        
        print(f"加载了 {len(problems)} 个待解决问题")
        
        # 解决每个问题
        for i, problem in enumerate(problems[:max_problems]):
            print(f"\n[{i+1}/{min(len(problems), max_problems)}] ", end="")
            self.solve_problem(problem)
        
        # 输出统计
        print("\n" + "=" * 50)
        print("自主推演完成")
        print("=" * 50)
        print(f"解决的问题数: {self.total_problems_solved}")
        print(f"运行的实验数: {self.total_experiments_run}")
        print(f"知识图谱条目数: {len(self.knowledge_graph.entries)}")


def main():
    """主函数"""
    print("=" * 50)
    print("阶段六：自主推演解决——假设生成与实验验证")
    print("=" * 50)
    
    # 导入第一阶段的世界
    from phase1_world_setup import VirtualWorld
    
    # 创建世界（无GUI模式）
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    agent = world.spawn_agent([0, 0, 0.2])
    
    # 创建自主推演系统
    system = AutonomousReasoningSystem(world, agent)
    
    # 运行推演
    system.run(max_problems=5)
    
    # 清理
    world.disconnect()
    
    print("\n阶段六完成！")


if __name__ == "__main__":
    main()
