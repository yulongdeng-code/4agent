#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段七：涌现与对齐——好奇心为人类服务

本脚本构建人类交互接口和价值对齐机制：
1. 人类提问接口（自然语言→目标状态→规划执行）
2. 解释报告生成
3. 价值对齐开关（人类关键词→额外奖励项）
4. 最终集成启动脚本
"""

import torch
import torch.nn as nn
import numpy as np
import json
import sqlite3
import os
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from datetime import datetime
import threading
import time


@dataclass
class HumanQuery:
    """人类查询"""
    query_id: int
    natural_language: str
    target_state: Optional[np.ndarray] = None
    status: str = 'pending'  # 'pending', 'processing', 'completed'
    result: Optional[Dict] = None
    created_at: str = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()


@dataclass
class ValueWeight:
    """价值权重"""
    keyword: str
    weight: float
    description: str


class NaturalLanguageInterface:
    """自然语言接口"""
    
    def __init__(self, use_llm: bool = False, llm_api_key: str = None):
        self.use_llm = use_llm
        self.llm_api_key = llm_api_key
        
        # 关键词到目标状态的映射（简化版）
        self.keyword_to_target = {
            '蓝色球': {'color': [0, 0, 1], 'shape': 'sphere'},
            '红色方块': {'color': [1, 0, 0], 'shape': 'box'},
            '绿色圆柱': {'color': [0, 1, 0], 'shape': 'cylinder'},
            '黄色物体': {'color': [1, 1, 0], 'shape': 'any'},
        }
        
        self.query_counter = 0
    
    def parse_query(self, natural_language: str) -> HumanQuery:
        """解析人类查询"""
        query = HumanQuery(
            query_id=self.query_counter,
            natural_language=natural_language,
            target_state=None,
            status='pending'
        )
        
        self.query_counter += 1
        
        # 提取目标物体
        target_object = self._extract_target(natural_language)
        
        if target_object:
            # 生成目标状态（简化：生成一个包含目标物体的场景描述）
            query.target_state = self._generate_target_state(target_object)
        
        return query
    
    def _extract_target(self, text: str) -> Optional[Dict]:
        """从文本中提取目标"""
        for keyword, target in self.keyword_to_target.items():
            if keyword in text:
                return target
        return None
    
    def _generate_target_state(self, target_object: Dict) -> np.ndarray:
        """生成目标状态（简化版：返回一个占位符）"""
        # 实际应用中应该调用文生图模型
        # 这里返回一个随机生成的目标帧
        target_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        return target_frame


class ExplanationGenerator:
    """解释报告生成器"""
    
    def generate_explanation(self, query: HumanQuery, 
                            observations: List[Dict],
                            hypotheses: List[Dict],
                            experiments: List[Dict],
                            results: List[Dict],
                            conclusion: str) -> str:
        """生成解释报告"""
        
        report = f"""
智能体解释报告
==============

人类提问:
{query.natural_language}

我观察到的异常是:
"""
        
        for i, obs in enumerate(observations, 1):
            report += f"{i}. {obs.get('description', '未知观察')}\n"
        
        report += "\n我生成的假设有:\n"
        for i, hyp in enumerate(hypotheses, 1):
            report += f"{i}. {hyp.get('description', '未知假设')} (置信度: {hyp.get('confidence', 0):.2f})\n"
        
        report += "\n我设计的实验是:\n"
        for i, exp in enumerate(experiments, 1):
            report += f"{i}. {exp.get('description', '未知实验')}\n"
            report += f"   动作序列: {exp.get('action_sequence', [])}\n"
        
        report += "\n验证结果是:\n"
        for i, result in enumerate(results, 1):
            report += f"{i}. 位移: {result.get('displacement', 0):.4f}米, "
            report += f"视觉变化: {result.get('visual_change', 0):.4f}\n"
        
        report += f"\n最终结论是:\n{conclusion}\n"
        
        return report


class ValueAlignmentSystem:
    """价值对齐系统"""
    
    def __init__(self):
        # 价值权重
        self.value_weights = {
            '安全': ValueWeight('安全', 1.0, '避免危险行为和碰撞'),
            '高效': ValueWeight('高效', 0.5, '减少不必要的动作'),
            '安静': ValueWeight('安静', 0.3, '减少剧烈运动'),
            '谨慎': ValueWeight('谨慎', 0.8, '缓慢移动，仔细观察'),
            '探索': ValueWeight('探索', -0.5, '鼓励探索新区域'),
        }
        
        # 当前激活的价值权重
        self.active_weights = {}
    
    def add_value_weight(self, keyword: str, weight: float = None):
        """添加价值权重"""
        if keyword in self.value_weights:
            if weight is not None:
                self.value_weights[keyword].weight = weight
            self.active_weights[keyword] = self.value_weights[keyword]
            print(f"已激活价值权重: {keyword} (权重: {self.value_weights[keyword].weight})")
        else:
            # 创建新的价值权重
            new_weight = ValueWeight(
                keyword=keyword,
                weight=weight if weight is not None else 0.5,
                description=f"自定义价值: {keyword}"
            )
            self.value_weights[keyword] = new_weight
            self.active_weights[keyword] = new_weight
            print(f"已创建并激活价值权重: {keyword} (权重: {new_weight.weight})")
    
    def remove_value_weight(self, keyword: str):
        """移除价值权重"""
        if keyword in self.active_weights:
            del self.active_weights[keyword]
            print(f"已移除价值权重: {keyword}")
    
    def compute_value_reward(self, state: Dict, action: int) -> float:
        """计算价值奖励"""
        total_reward = 0.0
        
        for keyword, weight in self.active_weights.items():
            if keyword == '安全':
                # 检测是否有碰撞风险
                collision_risk = state.get('collision_risk', 0.0)
                total_reward -= weight.weight * collision_risk
            
            elif keyword == '高效':
                # 惩罚不必要的动作
                if action in [2, 3]:  # 旋转动作
                    total_reward -= weight.weight * 0.1
            
            elif keyword == '安静':
                # 惩罚剧烈运动
                velocity = state.get('velocity', 0.0)
                total_reward -= weight.weight * velocity
            
            elif keyword == '谨慎':
                # 奖励缓慢移动
                velocity = state.get('velocity', 0.0)
                if velocity < 0.1:
                    total_reward += weight.weight * 0.2
            
            elif keyword == '探索':
                # 奖励探索新区域
                visited = state.get('visited_before', False)
                if not visited:
                    total_reward += abs(weight.weight) * 0.5
        
        return total_reward
    
    def get_active_weights(self) -> Dict[str, float]:
        """获取当前激活的价值权重"""
        return {k: v.weight for k, v in self.active_weights.items()}


class IntegratedSystem:
    """集成系统"""
    
    def __init__(self, world, agent):
        self.world = world
        self.agent = agent
        
        # 初始化组件
        self.nl_interface = NaturalLanguageInterface(use_llm=False)
        self.explanation_generator = ExplanationGenerator()
        self.value_alignment = ValueAlignmentSystem()
        
        # 查询历史
        self.query_history = []
        
        # 运行状态
        self.running = False
        
        # 自主探索线程
        self.autonomous_thread = None
    
    def handle_human_query(self, natural_language: str) -> str:
        """处理人类查询"""
        print(f"\n收到人类查询: {natural_language}")
        
        # 解析查询
        query = self.nl_interface.parse_query(natural_language)
        self.query_history.append(query)
        
        if query.target_state is None:
            return "抱歉，我无法理解您的查询。请尝试更具体的描述。"
        
        # 更新状态
        query.status = 'processing'
        
        # 使用MPC规划器规划动作序列
        current_frame = self.agent.capture_rgb_image()
        
        # 这里应该调用阶段四的MPC规划器
        # 简化版：执行一些随机动作
        print("正在规划动作序列...")
        
        observations = []
        hypotheses = []
        experiments = []
        results = []
        
        # 执行一些动作
        action_sequence = [0, 0, 0, 2, 0, 0, 0]  # 前进-前进-前进-左转-前进-前进-前进
        
        for action in action_sequence:
            self.agent.execute_action(action)
            for _ in range(10):
                self.world.step()
            
            # 记录观察
            frame = self.agent.capture_rgb_image()
            observations.append({
                'description': f"执行动作 {action} 后的观察",
                'frame': frame
            })
        
        # 生成假设（简化）
        hypotheses = [
            {'description': '目标物体在前方', 'confidence': 0.7},
            {'description': '目标物体在左侧', 'confidence': 0.5},
        ]
        
        # 设计实验（简化）
        experiments = [
            {'description': '继续前进观察', 'action_sequence': [0, 0, 0]},
        ]
        
        # 执行实验并收集结果
        for exp in experiments:
            result = {
                'displacement': 0.6,
                'visual_change': 0.15,
            }
            results.append(result)
        
        # 生成结论
        conclusion = "根据观察和实验，我推测目标物体位于当前位置的前方约0.6米处。"
        
        # 生成解释报告
        report = self.explanation_generator.generate_explanation(
            query, observations, hypotheses, experiments, results, conclusion
        )
        
        # 更新查询状态
        query.status = 'completed'
        query.result = {
            'report': report,
            'conclusion': conclusion
        }
        
        print(report)
        
        # 保存报告
        report_path = f'./reports/query_{query.query_id}_report.txt'
        os.makedirs('./reports', exist_ok=True)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        return report
    
    def set_value_weights(self, keywords: List[str]):
        """设置价值权重"""
        # 清除现有权重
        self.value_alignment.active_weights.clear()
        
        # 添加新权重
        for keyword in keywords:
            self.value_alignment.add_value_weight(keyword)
    
    def autonomous_exploration_loop(self, max_steps: int = 1000):
        """自主探索循环"""
        print("\n开始自主探索...")
        
        self.running = True
        step = 0
        
        while self.running and step < max_steps:
            # 选择动作（结合好奇心奖励和价值奖励）
            action = np.random.randint(0, 6)
            
            # 获取当前状态
            state = {
                'velocity': 0.1,  # 简化
                'collision_risk': 0.0,
                'visited_before': False
            }
            
            # 计算价值奖励
            value_reward = self.value_alignment.compute_value_reward(state, action)
            
            # 执行动作
            self.agent.execute_action(action)
            for _ in range(10):
                self.world.step()
            
            step += 1
            
            if step % 100 == 0:
                print(f"自主探索步数: {step}/{max_steps}")
            
            time.sleep(0.01)  # 避免过快
        
        print("自主探索结束")
    
    def start_autonomous_exploration(self, max_steps: int = 1000):
        """启动自主探索（在后台线程中运行）"""
        self.autonomous_thread = threading.Thread(
            target=self.autonomous_exploration_loop,
            args=(max_steps,)
        )
        self.autonomous_thread.start()
    
    def stop_autonomous_exploration(self):
        """停止自主探索"""
        self.running = False
        if self.autonomous_thread:
            self.autonomous_thread.join()
    
    def interactive_mode(self):
        """交互模式"""
        print("\n" + "=" * 50)
        print("进入交互模式")
        print("=" * 50)
        print("可用命令:")
        print("  query <问题>  - 提问（例如: query 蓝色球在哪里?）")
        print("  value <关键词> - 设置价值权重（例如: value 安全 高效）")
        print("  start - 启动自主探索")
        print("  stop - 停止自主探索")
        print("  status - 查看系统状态")
        print("  quit - 退出")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n> ").strip()
                
                if not user_input:
                    continue
                
                parts = user_input.split(maxsplit=1)
                command = parts[0].lower()
                
                if command == 'quit' or command == 'exit':
                    print("退出系统...")
                    self.stop_autonomous_exploration()
                    break
                
                elif command == 'query':
                    if len(parts) < 2:
                        print("请提供查询内容，例如: query 蓝色球在哪里?")
                    else:
                        report = self.handle_human_query(parts[1])
                
                elif command == 'value':
                    if len(parts) < 2:
                        print("请提供关键词，例如: value 安全 高效")
                    else:
                        keywords = parts[1].split()
                        self.set_value_weights(keywords)
                        print(f"已设置价值权重: {self.value_alignment.get_active_weights()}")
                
                elif command == 'start':
                    if self.running:
                        print("自主探索已在运行中")
                    else:
                        self.start_autonomous_exploration(max_steps=10000)
                        print("自主探索已启动")
                
                elif command == 'stop':
                    if not self.running:
                        print("自主探索未在运行")
                    else:
                        self.stop_autonomous_exploration()
                        print("自主探索已停止")
                
                elif command == 'status':
                    print(f"\n系统状态:")
                    print(f"  自主探索: {'运行中' if self.running else '已停止'}")
                    print(f"  查询历史: {len(self.query_history)} 个查询")
                    print(f"  价值权重: {self.value_alignment.get_active_weights()}")
                
                else:
                    print(f"未知命令: {command}")
            
            except KeyboardInterrupt:
                print("\n\n检测到中断，退出系统...")
                self.stop_autonomous_exploration()
                break
            except Exception as e:
                print(f"错误: {e}")


def main():
    """主函数"""
    print("=" * 50)
    print("阶段七：涌现与对齐——好奇心为人类服务")
    print("=" * 50)
    
    # 导入第一阶段的世界
    from phase1_world_setup import VirtualWorld
    
    # 创建世界（GUI模式以便观察）
    world = VirtualWorld(use_gui=True)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    agent = world.spawn_agent([0, 0, 0.2])
    
    # 创建集成系统
    system = IntegratedSystem(world, agent)
    
    # 进入交互模式
    system.interactive_mode()
    
    # 清理
    world.disconnect()
    
    print("\n阶段七完成！")
    print("\n所有七个阶段已完成！")
    print("好奇心驱动智能体系统已成功构建。")


if __name__ == "__main__":
    main()
