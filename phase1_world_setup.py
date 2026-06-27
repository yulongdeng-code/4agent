#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段一：创世——搭建虚拟世界与物理规则

本脚本创建一个PyBullet仿真环境，包含：
1. 5m×5m封闭房间，带方格纹理地面
2. 50个随机颜色、形状的积木
3. 带RGB摄像头、深度传感器和机械夹爪的智能体
4. 6个基础动作和键盘控制
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
import random
from typing import List, Tuple

class CuriousAgent:
    """好奇心驱动智能体"""
    
    def __init__(self, client_id: int):
        self.client_id = client_id
        self.robot_id = None
        self.camera_width = 640
        self.camera_height = 480
        
        # 动作定义
        self.actions = {
            'forward': 0,      # 前进0.2m
            'backward': 1,     # 后退0.2m
            'turn_left': 2,    # 左转15°
            'turn_right': 3,   # 右转15°
            'grasp': 4,        # 尝试抓取
            'release': 5       # 松开夹爪
        }
        
        self.current_orientation = [0, 0, 0, 1]  # 四元数
        self.gripper_state = 0  # 0: 张开, 1: 闭合
        self.grasped_object = None
        
    def spawn(self, position: List[float]):
        """在指定位置生成智能体"""
        # 创建智能体基座（简化为圆柱体）
        base_radius = 0.2
        base_height = 0.3
        
        # 创建基座碰撞体
        base_collision = p.createCollisionShape(
            p.GEOM_CYLINDER,
            radius=base_radius,
            height=base_height,
            physicsClientId=self.client_id
        )
        
        base_visual = p.createVisualShape(
            p.GEOM_CYLINDER,
            radius=base_radius,
            length=base_height,
            rgbaColor=[0.2, 0.6, 0.8, 1.0],
            physicsClientId=self.client_id
        )
        
        # 创建多体
        self.robot_id = p.createMultiBody(
            baseMass=10.0,
            baseCollisionShapeIndex=base_collision,
            baseVisualShapeIndex=base_visual,
            basePosition=position,
            baseOrientation=[0, 0, 0, 1],
            physicsClientId=self.client_id
        )
        
        # 设置摩擦力
        p.changeDynamics(self.robot_id, -1, lateralFriction=0.8, physicsClientId=self.client_id)
        
        print(f"智能体已生成于位置: {position}")
        
    def get_position(self) -> List[float]:
        """获取智能体当前位置"""
        if self.robot_id is None:
            return [0, 0, 0]
        pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client_id)
        return list(pos)
    
    def get_orientation(self) -> List[float]:
        """获取智能体当前朝向（四元数）"""
        if self.robot_id is None:
            return [0, 0, 0, 1]
        pos, orn = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client_id)
        return list(orn)
    
    def get_forward_direction(self) -> List[float]:
        """获取智能体前方方向向量"""
        orn = self.get_orientation()
        euler = p.getEulerFromQuaternion(orn)
        yaw = euler[2]
        return [np.cos(yaw), np.sin(yaw), 0]
    
    def move_forward(self, distance: float = 0.2):
        """前进指定距离"""
        pos = self.get_position()
        forward = self.get_forward_direction()
        new_pos = [
            pos[0] + forward[0] * distance,
            pos[1] + forward[1] * distance,
            pos[2]
        ]
        self._set_position(new_pos)
        
    def move_backward(self, distance: float = 0.2):
        """后退指定距离"""
        self.move_forward(-distance)
        
    def turn_left(self, angle_deg: float = 15):
        """左转指定角度"""
        orn = self.get_orientation()
        euler = p.getEulerFromQuaternion(orn)
        new_yaw = euler[2] + np.radians(angle_deg)
        new_orn = p.getQuaternionFromEuler([0, 0, new_yaw])
        p.resetBasePositionAndOrientation(
            self.robot_id,
            self.get_position(),
            new_orn,
            physicsClientId=self.client_id
        )
        
    def turn_right(self, angle_deg: float = 15):
        """右转指定角度"""
        self.turn_left(-angle_deg)
        
    def _set_position(self, position: List[float]):
        """设置智能体位置"""
        orn = self.get_orientation()
        p.resetBasePositionAndOrientation(
            self.robot_id,
            position,
            orn,
            physicsClientId=self.client_id
        )
    
    def try_grasp(self):
        """尝试抓取面前的物体"""
        # 获取智能体前方0.3m处的位置
        pos = self.get_position()
        forward = self.get_forward_direction()
        grasp_pos = [
            pos[0] + forward[0] * 0.3,
            pos[1] + forward[1] * 0.3,
            pos[2] + 0.1
        ]
        
        # 检测该位置的物体
        closest_objects = p.getClosestObjects(
            bodyA=self.robot_id,
            bodyB=-1,
            distance=0.35,
            physicsClientId=self.client_id
        )
        
        if closest_objects:
            # 抓取最近的非地面物体
            for obj in closest_objects:
                obj_id = obj[1]
                if obj_id != self.robot_id and obj_id != 0:  # 排除自身和地面
                    self.grasped_object = obj_id
                    self.gripper_state = 1
                    print(f"抓取到物体: {obj_id}")
                    return obj_id
        
        print("未抓取到物体")
        return None
    
    def release(self):
        """松开夹爪"""
        if self.grasped_object is not None:
            print(f"松开物体: {self.grasped_object}")
            self.grasped_object = None
        self.gripper_state = 0
    
    def execute_action(self, action_id: int):
        """执行指定动作"""
        action_map = {
            0: self.move_forward,
            1: self.move_backward,
            2: self.turn_left,
            3: self.turn_right,
            4: self.try_grasp,
            5: self.release
        }
        
        if action_id in action_map:
            if action_id < 4:  # 移动动作
                action_map[action_id]()
            elif action_id == 4:  # 抓取
                action_map[action_id]()
            else:  # 松开
                action_map[action_id]()
    
    def capture_rgb_image(self) -> np.ndarray:
        """捕获RGB图像"""
        pos = self.get_position()
        orn = self.get_orientation()
        euler = p.getEulerFromQuaternion(orn)
        
        # 相机参数
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=[pos[0], pos[1], pos[2] + 0.5],
            cameraTargetPosition=[
                pos[0] + np.cos(euler[2]),
                pos[1] + np.sin(euler[2]),
                pos[2] + 0.3
            ],
            cameraUpVector=[0, 0, 1]
        )
        
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=60.0,
            aspect=1.0,
            nearVal=0.1,
            farVal=100.0
        )
        
        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            width=self.camera_width,
            height=self.camera_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            physicsClientId=self.client_id
        )
        
        # 转换RGB图像格式
        rgb_img = np.reshape(rgb_img, (height, width, 4))[:, :, :3]
        return rgb_img
    
    def capture_depth_image(self) -> np.ndarray:
        """捕获深度图像"""
        pos = self.get_position()
        orn = self.get_orientation()
        euler = p.getEulerFromQuaternion(orn)
        
        view_matrix = p.computeViewMatrix(
            cameraEyePosition=[pos[0], pos[1], pos[2] + 0.5],
            cameraTargetPosition=[
                pos[0] + np.cos(euler[2]),
                pos[1] + np.sin(euler[2]),
                pos[2] + 0.3
            ],
            cameraUpVector=[0, 0, 1]
        )
        
        projection_matrix = p.computeProjectionMatrixFOV(
            fov=60.0,
            aspect=1.0,
            nearVal=0.1,
            farVal=100.0
        )
        
        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            width=self.camera_width,
            height=self.camera_height,
            viewMatrix=view_matrix,
            projectionMatrix=projection_matrix,
            physicsClientId=self.client_id
        )
        
        # 转换深度图像
        depth_img = np.reshape(depth_img, (height, width))
        return depth_img


class VirtualWorld:
    """虚拟世界环境"""
    
    def __init__(self, use_gui: bool = True):
        self.use_gui = use_gui
        self.client_id = -1
        self.room_size = 5.0  # 5m x 5m
        self.objects = []
        self.agent = None
        
    def initialize(self):
        """初始化PyBullet环境"""
        if self.use_gui:
            self.client_id = p.connect(p.GUI)
        else:
            self.client_id = p.connect(p.DIRECT)
        
        # 设置额外搜索路径
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        
        # 设置重力
        p.setGravity(0, 0, -9.81, physicsClientId=self.client_id)
        
        # 设置时间步长
        p.setTimeStep(1.0/240.0, physicsClientId=self.client_id)
        
        print("PyBullet环境初始化完成")
        
    def create_room(self):
        """创建5m×5m封闭房间"""
        # 创建带方格纹理的地面
        ground_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[self.room_size/2, self.room_size/2, 0.01],
            physicsClientId=self.client_id
        )
        
        # 创建方格纹理
        texture_id = self._create_checkerboard_texture()
        
        ground_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[self.room_size/2, self.room_size/2, 0.01],
            rgbaColor=[1, 1, 1, 1],
            textureUniqueId=texture_id,
            physicsClientId=self.client_id
        )
        
        ground_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=ground_collision,
            baseVisualShapeIndex=ground_visual,
            basePosition=[0, 0, -0.01],
            physicsClientId=self.client_id
        )
        
        # 创建四面墙壁
        wall_height = 2.0
        wall_thickness = 0.1
        
        walls = [
            # 北墙
            {
                'pos': [0, self.room_size/2, wall_height/2],
                'extents': [self.room_size/2, wall_thickness/2, wall_height/2]
            },
            # 南墙
            {
                'pos': [0, -self.room_size/2, wall_height/2],
                'extents': [self.room_size/2, wall_thickness/2, wall_height/2]
            },
            # 东墙
            {
                'pos': [self.room_size/2, 0, wall_height/2],
                'extents': [wall_thickness/2, self.room_size/2, wall_height/2]
            },
            # 西墙
            {
                'pos': [-self.room_size/2, 0, wall_height/2],
                'extents': [wall_thickness/2, self.room_size/2, wall_height/2]
            }
        ]
        
        for wall in walls:
            wall_collision = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=wall['extents'],
                physicsClientId=self.client_id
            )
            
            wall_visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=wall['extents'],
                rgbaColor=[0.8, 0.8, 0.8, 1.0],
                physicsClientId=self.client_id
            )
            
            p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=wall_collision,
                baseVisualShapeIndex=wall_visual,
                basePosition=wall['pos'],
                physicsClientId=self.client_id
            )
        
        print(f"房间创建完成: {self.room_size}m × {self.room_size}m")
        
    def _create_checkerboard_texture(self) -> int:
        """创建方格纹理"""
        texture_size = 256
        texture_data = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
        
        square_size = 32
        for i in range(texture_size):
            for j in range(texture_size):
                if (i // square_size + j // square_size) % 2 == 0:
                    texture_data[i, j] = [200, 200, 200]  # 浅灰
                else:
                    texture_data[i, j] = [100, 100, 100]  # 深灰
        
        texture_id = p.createTexture(
            texture_size,
            texture_size,
            texture_data.flatten().tolist(),
            physicsClientId=self.client_id
        )
        
        return texture_id
    
    def spawn_random_objects(self, num_objects: int = 50):
        """随机散布积木"""
        shapes = ['box', 'sphere', 'cylinder']
        colors = [
            [1, 0, 0, 1],      # 红
            [0, 1, 0, 1],      # 绿
            [0, 0, 1, 1],      # 蓝
            [1, 1, 0, 1],      # 黄
            [1, 0, 1, 1],      # 紫
            [0, 1, 1, 1],      # 青
            [1, 0.5, 0, 1],    # 橙
            [0.5, 0, 0.5, 1],  # 深紫
        ]
        
        for i in range(num_objects):
            shape = random.choice(shapes)
            color = random.choice(colors)
            
            # 随机位置（避开中心区域）
            x = random.uniform(-self.room_size/2 + 0.5, self.room_size/2 - 0.5)
            y = random.uniform(-self.room_size/2 + 0.5, self.room_size/2 - 0.5)
            
            # 确保不在智能体初始位置
            if abs(x) < 0.5 and abs(y) < 0.5:
                x += 1.0
            
            z = 0.1
            
            if shape == 'box':
                size = random.uniform(0.05, 0.15)
                collision = p.createCollisionShape(
                    p.GEOM_BOX,
                    halfExtents=[size, size, size],
                    physicsClientId=self.client_id
                )
                visual = p.createVisualShape(
                    p.GEOM_BOX,
                    halfExtents=[size, size, size],
                    rgbaColor=color,
                    physicsClientId=self.client_id
                )
            elif shape == 'sphere':
                radius = random.uniform(0.05, 0.1)
                collision = p.createCollisionShape(
                    p.GEOM_SPHERE,
                    radius=radius,
                    physicsClientId=self.client_id
                )
                visual = p.createVisualShape(
                    p.GEOM_SPHERE,
                    radius=radius,
                    rgbaColor=color,
                    physicsClientId=self.client_id
                )
            else:  # cylinder
                radius = random.uniform(0.05, 0.1)
                height = random.uniform(0.1, 0.2)
                collision = p.createCollisionShape(
                    p.GEOM_CYLINDER,
                    radius=radius,
                    height=height,
                    physicsClientId=self.client_id
                )
                visual = p.createVisualShape(
                    p.GEOM_CYLINDER,
                    radius=radius,
                    length=height,
                    rgbaColor=color,
                    physicsClientId=self.client_id
                )
            
            obj_id = p.createMultiBody(
                baseMass=0.5,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=[x, y, z],
                physicsClientId=self.client_id
            )
            
            # 设置物理属性
            p.changeDynamics(obj_id, -1, lateralFriction=0.5, physicsClientId=self.client_id)
            
            self.objects.append(obj_id)
        
        print(f"已生成 {num_objects} 个随机积木")
    
    def spawn_agent(self, position: List[float] = None):
        """生成智能体"""
        if position is None:
            position = [0, 0, 0.2]  # 房间中央
        
        self.agent = CuriousAgent(self.client_id)
        self.agent.spawn(position)
        
        return self.agent
    
    def step(self):
        """执行一步仿真"""
        p.stepSimulation(physicsClientId=self.client_id)
    
    def get_keyboard_input(self) -> int:
        """获取键盘输入"""
        keys = p.getKeyboardEvents(physicsClientId=self.client_id)
        
        # 定义键位映射
        key_map = {
            ord('w'): 0,  # 前进
            ord('s'): 1,  # 后退
            ord('a'): 2,  # 左转
            ord('d'): 3,  # 右转
            ord('e'): 4,  # 抓取
            ord('q'): 5,  # 松开
        }
        
        for key, state in keys.items():
            if state & p.KEY_WAS_TRIGGERED and key in key_map:
                return key_map[key]
        
        return -1
    
    def run_keyboard_control(self):
        """运行键盘控制循环"""
        print("\n=== 键盘控制模式 ===")
        print("W: 前进 0.2m")
        print("S: 后退 0.2m")
        print("A: 左转 15°")
        print("D: 右转 15°")
        print("E: 尝试抓取")
        print("Q: 松开夹爪")
        print("ESC: 退出")
        print("===================\n")
        
        while True:
            action = self.get_keyboard_input()
            
            if action >= 0:
                self.agent.execute_action(action)
                print(f"执行动作: {action}, 位置: {self.agent.get_position()}")
            
            self.step()
            time.sleep(1.0/60.0)
            
            # 检查ESC键
            keys = p.getKeyboardEvents(physicsClientId=self.client_id)
            if ord('\x1b') in keys:  # ESC
                print("退出键盘控制")
                break
    
    def disconnect(self):
        """断开PyBullet连接"""
        p.disconnect(physicsClientId=self.client_id)
        print("PyBullet环境已关闭")


def main():
    """主函数"""
    print("=" * 50)
    print("阶段一：创世——搭建虚拟世界与物理规则")
    print("=" * 50)
    
    # 创建虚拟世界
    world = VirtualWorld(use_gui=True)
    world.initialize()
    
    # 创建房间
    world.create_room()
    
    # 生成随机积木
    world.spawn_random_objects(50)
    
    # 生成智能体
    agent = world.spawn_agent([0, 0, 0.2])
    
    print("\n环境准备就绪！")
    print(f"智能体位置: {agent.get_position()}")
    print(f"房间中积木数量: {len(world.objects)}")
    
    # 运行键盘控制
    world.run_keyboard_control()
    
    # 清理
    world.disconnect()
    
    print("\n阶段一完成！")


if __name__ == "__main__":
    main()
