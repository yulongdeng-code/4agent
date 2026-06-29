#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
好奇心驱动智能体系统 - 完整运行脚本
在云端沙箱环境中运行所有七个阶段
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

# 设置matplotlib使用非交互式后端
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run_phase_1():
    """阶段一：搭建虚拟世界"""
    print("\n" + "="*60)
    print("阶段一：创世——搭建虚拟世界与物理规则")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    
    # 使用DIRECT模式（无GUI）
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    agent = world.spawn_agent([0, 0, 0.2])
    
    print(f"\n✓ 房间创建完成: 5m × 5m")
    print(f"✓ 积木数量: {len(world.objects)}")
    print(f"✓ 智能体位置: {agent.get_position()}")
    
    # 测试键盘控制（模拟）
    print("\n测试智能体动作...")
    test_actions = [0, 0, 2, 0, 0, 3, 4, 5]  # 前进、前进、左转、前进、前进、右转、抓取、松开
    for action in test_actions:
        agent.execute_action(action)
        for _ in range(10):
            world.step()
        pos = agent.get_position()
        print(f"  动作 {action} -> 位置: {[f'{p:.2f}' for p in pos]}")
    
    # 捕获图像
    rgb_img = agent.capture_rgb_image()
    depth_img = agent.capture_depth_image()
    print(f"\n✓ RGB图像形状: {rgb_img.shape}")
    print(f"✓ 深度图像形状: {depth_img.shape}")
    
    # 保存示例图像
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(rgb_img)
    plt.title('RGB Camera View')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.imshow(depth_img, cmap='hot')
    plt.title('Depth Camera View')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('./outputs/phase1_camera_views.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ 相机视图已保存到: ./outputs/phase1_camera_views.png")
    
    world.disconnect()
    print("\n✓ 阶段一完成")
    
    return True


def run_phase_2():
    """阶段二：好奇心驱动训练"""
    print("\n" + "="*60)
    print("阶段二：注入好奇心——实现预测误差即奖励")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    from phase2_curiosity_training import CuriosityTrainer, CuriosityEnv
    
    # 创建世界
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 创建训练器
    trainer = CuriosityTrainer(world, device='cpu')
    
    # 快速训练演示（减少步数）
    print("\n开始快速训练演示（1000步）...")
    model = trainer.train_ppo(total_timesteps=1000, save_dir='./checkpoints/')
    
    # 可视化训练曲线
    trainer.visualize_training(save_path='./outputs/phase2_training_curves.png')
    print(f"✓ 训练曲线已保存到: ./outputs/phase2_training_curves.png")
    
    # 收集好奇心数据用于热力图
    print("\n收集好奇心数据...")
    env = CuriosityEnv(world)
    obs, _ = env.reset()
    
    for step in range(100):
        action = model.predict(obs, deterministic=False)[0]
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        # 计算好奇心奖励
        curiosity_reward = trainer.compute_curiosity_reward(obs, action, next_obs)
        env.curiosity_rewards.append(curiosity_reward)
        
        obs = next_obs
        if terminated or truncated:
            break
    
    # 生成好奇心热力图
    trainer.visualize_curiosity_heatmap(env, save_path='./outputs/phase2_curiosity_heatmap.png')
    print(f"✓ 好奇心热力图已保存到: ./outputs/phase2_curiosity_heatmap.png")
    
    world.disconnect()
    print("\n✓ 阶段二完成")
    
    return True


def run_phase_3():
    """阶段三：惊奇事件收集与聚类"""
    print("\n" + "="*60)
    print("阶段三：提取意外——收集并归类惊奇事件")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    from phase3_surprise_events import SurpriseEventCollector
    
    # 创建世界
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 创建事件收集器
    collector = SurpriseEventCollector(world, window_size=20, threshold=0.03)
    
    # 收集事件（减少步数）
    print("\n收集惊奇事件（2000步）...")
    collector.collect_events(num_steps=2000, save_path='./outputs/surprise_events.pkl')
    
    print(f"\n✓ 收集的惊奇事件数: {len(collector.buffer)}")
    
    # 如果有足够的事件，进行聚类
    if len(collector.buffer) >= 50:
        print("\n开始SimCLR训练和聚类...")
        labels = collector.cluster_and_visualize(
            n_clusters=5,
            simclr_epochs=20
        )
        print(f"✓ 聚类可视化已保存到: ./outputs/cluster_visualizations/")
    else:
        print(f"\n事件数量不足（{len(collector.buffer)}/50），跳过聚类")
    
    world.disconnect()
    print("\n✓ 阶段三完成")
    
    return True


def run_phase_4():
    """阶段四：世界模型与MPC"""
    print("\n" + "="*60)
    print("阶段四：构建推演能力——世界模型与思维模拟")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    from phase4_world_model import collect_training_trajectories, WorldModelTrainer, MPCPlanner, RealityChecker
    
    # 创建世界
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 收集训练数据（减少数量）
    print("\n收集训练轨迹（20条）...")
    trajectories = collect_training_trajectories(world, num_trajectories=20, max_steps=30)
    
    # 训练世界模型
    print("\n训练世界模型...")
    trainer = WorldModelTrainer(device='cpu')
    trainer.train(trajectories, epochs=10, batch_size=8)
    trainer.save(path='./checkpoints/world_model.pth')
    print(f"✓ 世界模型已保存到: ./checkpoints/world_model.pth")
    
    # 创建MPC规划器
    planner = MPCPlanner(trainer, horizon=5, num_samples=50)
    
    # 创建现实检验器
    checker = RealityChecker(world, world.agent)
    
    # 演示规划与现实检验
    print("\n演示MPC规划与现实检验...")
    world.agent._set_position([0, 0, 0.2])
    world.agent._set_orientation([0, 0, 0, 1])
    
    current_frame = world.agent.capture_rgb_image()
    
    # 生成目标帧
    import random
    for _ in range(5):
        world.agent.execute_action(random.randint(0, 3))
        for _ in range(10):
            world.step()
    goal_frame = world.agent.capture_rgb_image()
    
    # 重置
    world.agent._set_position([0, 0, 0.2])
    world.agent._set_orientation([0, 0, 0, 1])
    for _ in range(10):
        world.step()
    
    # 规划
    print("执行MPC规划...")
    best_actions, predicted_frame = planner.plan(current_frame, goal_frame)
    
    # 现实检验
    result = checker.execute_and_compare(best_actions, predicted_frame)
    checker.visualize_comparison(result, save_path='./outputs/phase4_reality_check.png')
    print(f"✓ 现实检验可视化已保存到: ./outputs/phase4_reality_check.png")
    
    accuracy = checker.compute_accuracy()
    print(f"\n✓ 思维准确率: {accuracy:.4f}")
    
    world.disconnect()
    print("\n✓ 阶段四完成")
    
    return True


def run_phase_5():
    """阶段五：异常检测与问题生成"""
    print("\n" + "="*60)
    print("阶段五：定义问题——从异常中生成待解决的目标")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    from phase5_anomaly_detection import AnomalyDetectionSystem
    
    # 创建世界
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    world.spawn_agent([0, 0, 0.2])
    
    # 创建异常检测系统
    system = AnomalyDetectionSystem(world, device='cpu')
    
    # 构建常态基线
    print("\n构建常态基线...")
    system.build_baseline(num_steps=200, vae_epochs=10)
    
    # 检测异常
    print("\n检测异常...")
    system.detect_anomalies(num_steps=200)
    
    # 可视化结果
    system.visualize_results()
    
    # 获取待解决问题
    problems = system.get_pending_problems()
    print(f"\n✓ 生成的待解决问题数: {len(problems)}")
    
    world.disconnect()
    print("\n✓ 阶段五完成")
    
    return True


def run_phase_6():
    """阶段六：自主推演"""
    print("\n" + "="*60)
    print("阶段六：自主推演解决——假设生成与实验验证")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    from phase6_autonomous_reasoning import AutonomousReasoningSystem
    
    # 创建世界
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    agent = world.spawn_agent([0, 0, 0.2])
    
    # 创建自主推演系统
    system = AutonomousReasoningSystem(world, agent, task_queue_db='./task_queue.db')
    
    # 运行推演
    print("\n开始自主推演...")
    system.run(max_problems=3)
    
    print(f"\n✓ 解决的问题数: {system.total_problems_solved}")
    print(f"✓ 运行的实验数: {system.total_experiments_run}")
    print(f"✓ 知识图谱条目数: {len(system.knowledge_graph.entries)}")
    
    world.disconnect()
    print("\n✓ 阶段六完成")
    
    return True


def run_phase_7():
    """阶段七：人类交互"""
    print("\n" + "="*60)
    print("阶段七：涌现与对齐——好奇心为人类服务")
    print("="*60)
    
    from phase1_world_setup import VirtualWorld
    from phase7_human_interaction import IntegratedSystem
    
    # 创建世界
    world = VirtualWorld(use_gui=False)
    world.initialize()
    world.create_room()
    world.spawn_random_objects(50)
    agent = world.spawn_agent([0, 0, 0.2])
    
    # 创建集成系统
    system = IntegratedSystem(world, agent)
    
    # 演示人类查询
    print("\n演示人类查询...")
    
    queries = [
        "蓝色球在哪里？",
        "红色方块为什么会移动？",
        "房间里有什么异常？"
    ]
    
    for query in queries:
        print(f"\n人类提问: {query}")
        report = system.handle_human_query(query)
        print("-" * 60)
    
    # 设置价值权重
    print("\n设置价值权重...")
    system.set_value_weights(['安全', '高效'])
    print(f"✓ 当前价值权重: {system.value_alignment.get_active_weights()}")
    
    # 短暂自主探索
    print("\n启动短暂自主探索（100步）...")
    system.start_autonomous_exploration(max_steps=100)
    import time
    time.sleep(2)
    system.stop_autonomous_exploration()
    
    world.disconnect()
    print("\n✓ 阶段七完成")
    
    return True


def main():
    """主函数：运行所有阶段"""
    print("="*60)
    print("好奇心驱动智能体系统 - 完整运行")
    print("="*60)
    
    # 创建输出目录
    os.makedirs('./outputs', exist_ok=True)
    os.makedirs('./checkpoints', exist_ok=True)
    os.makedirs('./reports', exist_ok=True)
    
    # 运行所有阶段
    phases = [
        ("阶段一：搭建虚拟世界", run_phase_1),
        ("阶段二：好奇心训练", run_phase_2),
        ("阶段三：惊奇事件收集", run_phase_3),
        ("阶段四：世界模型与MPC", run_phase_4),
        ("阶段五：异常检测", run_phase_5),
        ("阶段六：自主推演", run_phase_6),
        ("阶段七：人类交互", run_phase_7),
    ]
    
    results = []
    for name, phase_func in phases:
        try:
            success = phase_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n✗ {name} 失败: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # 输出总结
    print("\n" + "="*60)
    print("运行总结")
    print("="*60)
    
    for name, success in results:
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{status} - {name}")
    
    success_count = sum(1 for _, s in results if s)
    print(f"\n总计: {success_count}/{len(results)} 个阶段成功完成")
    
    # 列出生成的文件
    print("\n生成的文件:")
    for root, dirs, files in os.walk('./outputs'):
        for file in files:
            filepath = os.path.join(root, file)
            size = os.path.getsize(filepath)
            print(f"  {filepath} ({size} bytes)")
    
    print("\n" + "="*60)
    print("好奇心驱动智能体系统运行完成！")
    print("="*60)


if __name__ == "__main__":
    main()
