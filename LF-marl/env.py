import heapq
import os
import datetime
import math
import numpy as np
import cv2
import copy
from xlwt import Workbook
import xlrd
from enum import Enum
import rvo.math as rvo_math
from rvo.vector import Vector2
from rvo.simulator import Simulator

'''
Opencv与Numpy坐标转换说明：
opencv = [width(x), height(y)]
numpy  = [row(y), column(x)]
'''

# === 环境物理参数 (单位: 米) ===
Floor_L = 50.0  # 楼层外长 (-25 ~ 25)
Floor_W = 20.0  # 楼层外宽 (-10 ~ 10)
Outer_Wall_Thick = 0.8  # 加厚外墙
Inner_Wall_Thick = 0.4  # 内部隔断墙
Corr_W = 3.4    # 走廊宽   #############修改4.0#############
Exit_W = 3.4    # 出口宽   #############修改3.0#############
door_width_large = 2.6  # 大门宽度
door_width_small = 1.6  # 小门宽度  #############修改1.3#############

# 智能体参数
Max_Speed = 1.4
Radius = 0.3
action_size = 8

# === 渲染窗口参数 ===
# 保持物理世界的宽高比 50:20 = 2.5:1
width = 1000   # 对应物理世界的长 (x轴)
height = 400   # 对应物理世界的宽 (y轴)

# === 强化学习状态空间参数 ===
# 输入形状: (84, 210)
img_h = 84
img_w = 210
img_dim = (img_h, img_w)
max_steps = 120

class Direction(Enum):
    Forward = 0
    Backward = 1
    FR = 2
    FL = 3
    BR = 4
    BL = 5
    Right = 6
    Left = 7
    Stop = 8

class Map_Screen(object):
    def __init__(self, map_min_x, map_max_x, map_min_y, map_max_y, screen_x, screen_y):
        self.update(map_min_x, map_max_x, map_min_y,
                    map_max_y, screen_x, screen_y)

    def update(self, map_min_x, map_max_x, map_min_y, map_max_y, screen_x, screen_y):
        self.map_minX = map_min_x
        self.map_maxX = map_max_x
        self.map_minY = map_min_y
        self.map_maxY = map_max_y
        self.map_h = map_max_y - map_min_y
        self.map_w = map_max_x - map_min_x
        self.win_x = screen_x
        self.win_y = screen_y
        self.scale_x = self.win_x / self.map_w 
        self.scale_y = self.win_y / self.map_h 

    def map_to_screen(self, point):
        # x轴从左到右映射
        screen_x = (point.x - self.map_minX) * self.scale_x
        # y轴需要反转
        screen_y = self.win_y - (point.y - self.map_minY) * self.scale_y
        
        if math.isnan(screen_x) or math.isnan(screen_y):
            return [0, 0]
        return [int(screen_x), int(screen_y)]

    def screen_to_map(self, screen):
        map_x = screen[0] / self.scale_x + self.map_minX
        map_y = (self.win_y - screen[1]) / self.scale_y + self.map_minY
        return Vector2(map_x, map_y)

class PanicEnv(Simulator):
    def __init__(self, num_agents=30, load_agents=True, read_agents=False, action_repeat=4, render=True, group_size=4):
        super(PanicEnv, self).__init__()
        self.render = bool(render)
        PanicEnv.render_enabled = self.render
        if self.render: cv2.destroyAllWindows()
        self.clear_images()
        
        # 状态空间修改为 (Channel, Height, Width)
        self.observation_space = (action_repeat, img_h, img_w)
        self.action_space = action_size
        self.goals = []
        self.arrived = [False for _ in range(num_agents)]
        self.d_prev = []
        self.v_prev = []
        self.colors = []
        
        global glo_num_agents
        glo_num_agents = num_agents
        
        # === Leader-Follower 分组数据结构 ===
        self.group_size = group_size  # 每组人数（默认4人）
        self.groups = []  # [(leader_idx, [follower_idx1, follower_idx2, ...]), ...]
        self.agent_roles = []  # 'L' (Leader) 或 'F' (Follower)
        self.agent_to_group = {}  # agent_idx -> group_id
        self.follower_to_leader = {}  # follower_idx -> leader_idx
        
        # 用于reset时恢复分组的原始数据
        self.groups_original = []
        self.agent_roles_original = []
        self.agent_to_group_original = {}
        self.follower_to_leader_original = {}
        
        self.spawn_zones = [] # 用于存储合法的生成区域
        self.setup_scenario(num_agents, load_agents=load_agents, read_agents=read_agents)
        self.cur_step = 0

    def setup_scenario(self, num_agents, load_agents=False, read_agents=False):
        self.phys_dt = 0.25 # 真实物理移动时间步长，需要短一点，不然rvo一步跨太远容易穿墙
        self.set_time_step(self.phys_dt)
        
        # RVO 参数设置
        neighbor_dist = 2.0
        max_neighbors = 8
        time_horizon = 2.5
        time_horizon_obst = 2.5

        self.set_agent_defaults(neighbor_dist, max_neighbors, time_horizon, time_horizon_obst,
                                Radius, Max_Speed, Vector2(0., 0.))
        
        # 初始化楼层平面图
        extent = (-100., -100., 100., 100.)
        extent = self.init_floor_plan(num_agents, load_agents, read_agents)
        print("Floor Plan scenario has been initialized.")

        # View初始化
        self.view = Map_Screen(extent[0], extent[2], extent[1], extent[3], width, height)
        self._redraw_background()

    def reset(self, save_screenshots=False):
        self.reset_room()
        self.clear_images()
        self.cur_step = 0
        self.set_preferred_velocities()
        # 走一步物理仿真，让速度和奖励生效
        self.simulate()
        self.get_rewards()
        self.get_states(save_screenshots)
        return self.states_ext
    
    def simulate(self):
        self.step_(self.arrived)

    def _redraw_background(self):
        img = np.ones((height, width, 3), np.uint8) * 0 # 黑色背景
        img = self.draw_polygon(img, black_walls=False) # 灰色墙壁
        cv2.imwrite('screenshots/background.png', img)

        img2 = np.ones((height, width, 3), np.uint8) * 255 # 白色背景
        img2 = self.draw_polygon(img2, black_walls=True)  # 黑色墙壁
        cv2.imwrite('screenshots/background_white.png', img2)

    def step(self, actions, save_screenshots=False):
        """
        执行一步环境交互
        
        Args:
            actions: Leader的动作列表，长度等于存活Leader数量
            save_screenshots: 是否保存截图
        
        Returns:
            states_ext: 只包含Leader的观测图像
            rewards: 只包含Leader的奖励
            dones: 所有智能体的到达标记
            end: 是否全部结束
        """
        # 0. 删除到达agent
        index = 0
        while index < self.num_agents:
            if self.arrived[index] is True:
                self.delete_agent(index)
            else:
                index += 1
        num_agents = self.num_agents
        
        # 1. 设置速度：Leader使用RL动作，Follower使用跟随机制
        leader_action_idx = 0
        for i in range(num_agents):
            if self.arrived[i]:
                continue
            
            if i < len(self.agent_roles) and self.agent_roles[i] == 'L':
                # Leader: 从actions数组获取RL动作
                if leader_action_idx < len(actions):
                    v_rl = PanicEnv.action_to_vector_discrete(actions[leader_action_idx])
                    self.set_agent_pref_velocity(i, v_rl)
                    leader_action_idx += 1
            else:
                # Follower: 使用社会力模型跟随
                v_follow = self._compute_follower_velocity(i)
                self.set_agent_pref_velocity(i, v_follow)

        # rl感知时间步长 = 0.5s
        sub_steps = int(0.5 / self.phys_dt)
        for _ in range(sub_steps):
            self.simulate()
        
        # 3. 结算
        self.reached_goal()
        self.get_states(save_screenshots)
        rewards = self.get_rewards()
        
        # 只返回Leader的done状态
        leader_dones = [self.arrived[i] for i in range(len(self.arrived)) 
                       if i < len(self.agent_roles) and self.agent_roles[i] == 'L']
        
        # 判断是否结束：所有Leader完成疏散 或 超过最大步数
        all_leaders_done = all(leader_dones) if len(leader_dones) > 0 else True
        end = all_leaders_done or self.cur_step >= max_steps
        
        self.cur_step += 1

        global_state = self.get_global_state()
        mixing_reward = self.get_mixing_reward(rewards)

        return self.states_ext, rewards, leader_dones, end, global_state, mixing_reward

    def get_global_state(self):
        half_L = Floor_L / 2.0
        half_W = Floor_W / 2.0
        T_max = max_steps
        D_max = self.max_path_distance if hasattr(self, 'max_path_distance') else 60.0
        d_norm = 5.0

        global_state = []

        current_to_original = getattr(self, 'current_to_original_idx', {i: i for i in range(self.num_agents)})

        for i in range(self.num_agents):
            if i < len(self.agent_roles) and self.agent_roles[i] == 'L' and not self.arrived[i]:
                agent = self.agents_[i]
                pos = agent.position_

                x_norm = (pos.x + half_L) / Floor_L
                y_norm = (pos.y + half_W) / Floor_W
                x_norm = max(0.0, min(1.0, x_norm))
                y_norm = max(0.0, min(1.0, y_norm))

                geo_dist = self.get_geo_distance(pos)
                V_i = min(1.0, geo_dist / D_max)

                original_idx = current_to_original.get(i, i)
                original_followers = []
                for leader_idx, followers in self.groups_original:
                    if leader_idx == original_idx:
                        original_followers = followers
                        break

                total_original = len(original_followers)
                remaining_followers = 0
                total_dist = 0.0

                original_to_current = {v: k for k, v in current_to_original.items()}

                for f_orig_idx in original_followers:
                    f_current_idx = original_to_current.get(f_orig_idx, -1)
                    if f_current_idx >= 0 and f_current_idx < len(self.arrived) and not self.arrived[f_current_idx]:
                        remaining_followers += 1
                        if f_current_idx < self.num_agents:
                            f_pos = self.agents_[f_current_idx].position_
                            dist = np.sqrt((pos.x - f_pos.x)**2 + (pos.y - f_pos.y)**2)
                            total_dist += dist

                r_i = remaining_followers / max(1, total_original)

                if remaining_followers > 0:
                    avg_dist = total_dist / remaining_followers
                    d_i = min(1.0, avg_dist / d_norm)
                else:
                    d_i = 0.0

                global_state.extend([x_norm, y_norm, V_i, r_i, d_i])

        t_norm = min(1.0, self.cur_step / T_max)

        total_agents = glo_num_agents
        remaining_agents = sum(1 for a in self.arrived if not a)
        n_remain_ratio = remaining_agents / max(1, total_agents)

        global_state.extend([t_norm, n_remain_ratio])

        return np.array(global_state, dtype=np.float32)

    def get_mixing_reward(self, leader_rewards):
        if len(leader_rewards) == 0:
            return 0.0
        return np.mean(leader_rewards)

    def get_num_total_leaders(self):
        return sum(1 for r in self.agent_roles_original if r == 'L')

    def init_floor_plan(self, num_agents, load_agents=True, read_agents=False):
        self.walls = []

        half_L = Floor_L / 2.0
        half_W = Floor_W / 2.0
        half_corr = Corr_W / 2.0
        half_exit = Exit_W / 2.0
        bot_exit_x = -22.0

        JOIN_EPS = 1e-2

        def add_wall_rect(cx, cy, w, h):
            half_w, half_h = w / 2.0, h / 2.0
            wall = [
                Vector2(cx - half_w, cy - half_h),
                Vector2(cx + half_w, cy - half_h),
                Vector2(cx + half_w, cy + half_h),
                Vector2(cx - half_w, cy + half_h)
            ]
            self.walls.append(wall)
            self.add_obstacle(wall)

        top_wall_y = half_W + Outer_Wall_Thick / 2.0
        add_wall_rect(0, top_wall_y, Floor_L + 2 * Outer_Wall_Thick, Outer_Wall_Thick)
        
        # 2-3. 底部外墙
        bot_wall_y = -half_W - Outer_Wall_Thick / 2.0
        add_wall_rect(0, bot_wall_y, Floor_L + 2 * Outer_Wall_Thick, Outer_Wall_Thick)
        
        # 4-7. 左右侧外墙 (中心各留3m出口)
        side_seg_height = half_W - half_exit
        side_seg_y = half_exit + side_seg_height / 2.0
        
        for wall_x, sign in [(-half_L - Outer_Wall_Thick / 2.0, -1), (half_L + Outer_Wall_Thick / 2.0, 1)]:
            add_wall_rect(wall_x, side_seg_y, Outer_Wall_Thick, side_seg_height)
            add_wall_rect(wall_x, -side_seg_y, Outer_Wall_Thick, side_seg_height)
                
        # ========== 第二部分：垂直隔断墙 (10处：上下各5条) ==========
        
        divider_height = (half_W - half_corr) - JOIN_EPS * 2.0
        divider_positions = [-18.8, -12.4, 0.0, 12.4, 18.8]
        
        for x in divider_positions:
            add_wall_rect(x, half_corr + divider_height / 2.0, Inner_Wall_Thick, divider_height)
            add_wall_rect(x, -half_corr - divider_height / 2.0, Inner_Wall_Thick, divider_height)
        
        # ========== 第三部分：房门墙 (带门洞的走廊墙) ==========
        
        def build_corridor_wall(x_start, x_end, y_center, door_specs):
            """
            构建带门洞的水平墙
            door_specs: [(位置, 宽度), ...], 位置='L'/'M'/'R'
            """
            holes = []
            
            for position, width in door_specs:
                if position == 'L':
                    center = x_start + width / 2.0
                elif position == 'R':
                    center = x_end - width / 2.0
                elif position == 'M':
                    center = (x_start + x_end) / 2.0
                else:
                    continue
                holes.append((center - width / 2.0, center + width / 2.0))
            
            holes.sort(key=lambda h: h[0])
            
            # 填充门洞间的墙段
            cursor = x_start
            for hole_start, hole_end in holes:
                if hole_start - cursor > 0.1:
                    add_wall_rect(cursor + (hole_start - cursor) / 2.0, y_center,
                                hole_start - cursor, Inner_Wall_Thick)
                cursor = hole_end
            
            if x_end - cursor > 0.1:
                add_wall_rect(cursor + (x_end - cursor) / 2.0, y_center,
                            x_end - cursor, Inner_Wall_Thick)
        
        # 房间配置 (X范围, 门配置)
        top_y = half_corr + Inner_Wall_Thick / 2.0
        bot_y = -half_corr - Inner_Wall_Thick / 2.0
        
        # 上侧5个房间 (第6个为开放区，不建墙)
        top_rooms = [
            ((-25, -19), [('R', door_width_small)]),
            ((-18.6, -12.6), [('R', door_width_small)]),
            ((-12.2, -0.2), [('L', door_width_large), ('R', door_width_small)]),
            ((0.2, 12.2), [('L', door_width_large), ('R', door_width_small)]),
            ((12.6, 18.6), [('R', door_width_small)])
        ]
        
        for (x_start, x_end), doors in top_rooms:
            build_corridor_wall(x_start, x_end, top_y, doors)
        
        # 下侧5个房间 (第1个为出口区，不建墙)
        bot_rooms = [
            ((-18.6, -12.6), [('M', door_width_large)]),
            ((-12.2, -0.2), [('L', door_width_large), ('R', door_width_small)]),
            ((0.2, 12.2), [('L', door_width_large), ('R', door_width_small)]),
            ((12.6, 18.6), [('L', door_width_small)]),
            ((19.0, 25), [('L', door_width_small)])
        ]
        
        for (x_start, x_end), doors in bot_rooms:
            build_corridor_wall(x_start, x_end, bot_y, doors)
        
        self.process_obstacles()

        # ========== 设置出口位置 ==========
        self.exit1 = Vector2(-half_L - 2.0, 0.0)
        self.exit2 = Vector2(half_L + 2.0, 0.0)
        self.goals = [[self.exit1, self.exit2] for _ in range(num_agents)]
        
        # ========== 定义Agent生成区域 ==========
        spawn_margin = 0.5
        self.spawn_zones = []
        
        # 上侧5个房间区域
        top_zones = [(-25, -19), (-18.6, -12.6), (-12.2, -0.2), (0.2, 12.2), (12.6, 18.6)]
        for x_start, x_end in top_zones:
            self.spawn_zones.append([
                x_start + spawn_margin, x_end - spawn_margin,
                half_corr + Inner_Wall_Thick + spawn_margin, half_W - spawn_margin
            ])
        
        # 下侧5个房间区域
        bot_zones = [(-18.6, -12.6), (-12.2, -0.2), (0.2, 12.2), (12.6, 18.6), (19.0, 25)]
        for x_start, x_end in bot_zones:
            self.spawn_zones.append([
                x_start + spawn_margin, x_end - spawn_margin,
                -half_W + spawn_margin, -half_corr - Inner_Wall_Thick - spawn_margin
            ])

        # ========== 记录每个房间的房门中心位置 ==========
        self.room_door_centers = []  # zone_idx -> [door_center_positions] (可能有多个门)
        
        # 上侧5个房间的房门位置
        # 房间0: (-25, -19), 右侧小门
        self.room_door_centers.append([Vector2(-19.0 - door_width_small/2, half_corr)])
        # 房间1: (-18.6, -12.6), 右侧小门
        self.room_door_centers.append([Vector2(-12.6 - door_width_small/2, half_corr)])
        # 房间2: (-12.2, -0.2), 左侧大门 + 右侧小门（两个门）
        self.room_door_centers.append([
            Vector2(-12.2 + door_width_large/2, half_corr),  # 左侧大门
            Vector2(-0.2 - door_width_small/2, half_corr)    # 右侧小门
        ])
        # 房间3: (0.2, 12.2), 左侧大门 + 右侧小门（两个门）
        self.room_door_centers.append([
            Vector2(0.2 + door_width_large/2, half_corr),    # 左侧大门
            Vector2(12.2 - door_width_small/2, half_corr)    # 右侧小门
        ])
        # 房间4: (12.6, 18.6), 右侧小门
        self.room_door_centers.append([Vector2(18.6 - door_width_small/2, half_corr)])
        
        # 下侧5个房间的房门位置
        # 房间5: (-18.6, -12.6), 中门大门
        self.room_door_centers.append([Vector2((-18.6 + -12.6) / 2, -half_corr)])
        # 房间6: (-12.2, -0.2), 左侧大门 + 右侧小门（两个门）
        self.room_door_centers.append([
            Vector2(-12.2 + door_width_large/2, -half_corr),  # 左侧大门
            Vector2(-0.2 - door_width_small/2, -half_corr)    # 右侧小门
        ])
        # 房间7: (0.2, 12.2), 左侧大门 + 右侧小门（两个门）
        self.room_door_centers.append([
            Vector2(0.2 + door_width_large/2, -half_corr),    # 左侧大门
            Vector2(12.2 - door_width_small/2, -half_corr)    # 右侧小门
        ])
        # 房间8: (12.6, 18.6), 左侧小门
        self.room_door_centers.append([Vector2(12.6 + door_width_small/2, -half_corr)])
        # 房间9: (19.0, 25), 左侧小门
        self.room_door_centers.append([Vector2(19.0 + door_width_small/2, -half_corr)])

        # === 6. 生成距离场 ===
        self.generate_distance_map()

        # === 7. Agent 初始化 ===
        if read_agents:
            self.read_agents_from_file(f'agents_info/{num_agents}agents_info.xls')
        elif load_agents or not hasattr(self, 'coordinates') or len(self.coordinates) == 0:
            self.random_agents_floor_plan(num_agents)

        return (-half_L - 1.0, -half_W - 1.0, half_L + 1.0, half_W + 1.0)
        
    def generate_distance_map(self):
        """生成基于网格的测地线距离场"""
        
        # 1. 定义网格分辨率
        self.grid_res = 0.1
        # 精确计算网格尺寸：包含内部空间和外墙厚度
        h_grid = int((Floor_W + 2 * Outer_Wall_Thick) / self.grid_res)
        w_grid = int((Floor_L + 2 * Outer_Wall_Thick) / self.grid_res)
        
        # 0: 可通行, 1: 障碍物
        grid = np.zeros((h_grid, w_grid), dtype=np.uint8) # 改为 uint8 以便 cv2 处理
        
        # 定义坐标转换闭包函数
        # 物理坐标范围: x ∈ [-Floor_L/2 - Outer_Wall_Thick, Floor_L/2 + Outer_Wall_Thick]
        #               y ∈ [-Floor_W/2 - Outer_Wall_Thick, Floor_W/2 + Outer_Wall_Thick]
        # 网格坐标: r[0, h_grid-1], c[0, w_grid-1]. r向下为正 (图片坐标系).
        # 注意：使用 round() 而不是 int() 以减少边界误差
        def to_grid(x, y):
            c = round((x + Floor_L/2.0 + Outer_Wall_Thick) / self.grid_res)
            r = round((Floor_W/2.0 + Outer_Wall_Thick - y) / self.grid_res)
            return max(0, min(h_grid-1, r)), max(0, min(w_grid-1, c))

        def from_grid(r, c):
            """将网格坐标转换回物理坐标（网格中心点）"""
            x = c * self.grid_res - Floor_L/2.0 - Outer_Wall_Thick
            y = Floor_W/2.0 + Outer_Wall_Thick - r * self.grid_res
            return x, y
        
        self.to_grid_func = to_grid
        self.from_grid_func = from_grid

        # 2. 栅格化墙壁 - 使用精确的多边形填充
        for wall in self.walls:
            # 将物理坐标的墙壁顶点转换为网格坐标
            pts = []
            for p in wall:
                r, c = to_grid(p.x, p.y)
                pts.append([c, r])  # cv2.fillPoly 需要 [x, y] 格式
            
            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            # 使用 fillPoly 精确填充多边形区域
            cv2.fillPoly(grid, [pts], 1)

        # 3. 初始化
        self.dist_map = np.full((h_grid, w_grid), np.inf, dtype=np.float32)
        pq = []  # (dist, r, c)

        for ex in [self.exit1, self.exit2]:
            r, c = to_grid(ex.x, ex.y)
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h_grid and 0 <= nc < w_grid and grid[nr, nc] == 0:
                        if 0.0 < self.dist_map[nr, nc]:
                            self.dist_map[nr, nc] = 0.0
                            heapq.heappush(pq, (0.0, nr, nc))

        # 4. 执行（8邻域 + 直/对角代价）
        directions = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
        dist_step_straight = self.grid_res
        dist_step_diag = self.grid_res * 1.41421356

        while pq:
            curr_dist, r, c = heapq.heappop(pq)
            if curr_dist != self.dist_map[r, c]:
                continue  # 过期条目

            for i, (dr, dc) in enumerate(directions):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h_grid and 0 <= nc < w_grid and grid[nr, nc] == 0:
                    step_cost = dist_step_diag if i >= 4 else dist_step_straight
                    nd = curr_dist + step_cost
                    if nd < self.dist_map[nr, nc]:
                        self.dist_map[nr, nc] = nd
                        heapq.heappush(pq, (nd, nr, nc))
        
        # 对双门房间进行二次势能场生成
        self.regenerate_dual_door_rooms(grid, to_grid)

        # 后处理，用于画图
        valid_mask = np.isfinite(self.dist_map)
        max_valid_dist = self.dist_map[valid_mask].max() if valid_mask.any() else 100.0
        self.max_path_distance = float(max_valid_dist)
        self.dist_map[~valid_mask] = max_valid_dist + 50

        print(f"Dijkstra Map Generated. Max Path Distance: {max_valid_dist:.2f}m")
            
        # self.visualize_potential_field()

    def get_geo_distance(self, pos):
        if not hasattr(self, 'dist_map'): return 0.0
        r, c = self.to_grid_func(pos.x, pos.y)
        return self.dist_map[r, c]
    
    def regenerate_dual_door_rooms(self, grid, to_grid):
        """
        对双门房间进行二次势能场生成，实现均衡疏散。
        
        针对四个双门房间：
        - 上侧两个：(-12.2, -0.2), (0.2, 12.2)
        - 下侧两个：(-12.2, -0.2), (0.2, 12.2)
        
        策略：
        1. 识别房间边界和两个门的位置
        2. 获取两个门在走廊中的势能值，取平均作为统一门势能
        3. 对房间内部重新运行Dijkstra，从两个门同时出发
        """
        # 定义四个双门房间的配置
        # 格式：(x_min, x_max, y_min, y_max, 门1位置, 门2位置, 房间类型)
        dual_door_rooms = [
            # 上侧左房间：左门(大) + 右门(小)
            {
                'x_range': (-12.2, -0.2),
                'y_range': (Corr_W/2, Floor_W/2),
                'door1': {'pos': 'left', 'width': door_width_large},
                'door2': {'pos': 'right', 'width': door_width_small},
            },
            # 上侧右房间：左门(大) + 右门(小)
            {
                'x_range': (0.2, 12.2),
                'y_range': (Corr_W/2, Floor_W/2),
                'door1': {'pos': 'left', 'width': door_width_large},
                'door2': {'pos': 'right', 'width': door_width_small},
            },
            # 下侧左房间：左门(大) + 右门(小)
            {
                'x_range': (-12.2, -0.2),
                'y_range': (-Floor_W/2, -Corr_W/2),
                'door1': {'pos': 'left', 'width': door_width_large},
                'door2': {'pos': 'right', 'width': door_width_small},
            },
            # 下侧右房间：左门(大) + 右门(小)
            {
                'x_range': (0.2, 12.2),
                'y_range': (-Floor_W/2, -Corr_W/2),
                'door1': {'pos': 'left', 'width': door_width_large},
                'door2': {'pos': 'right', 'width': door_width_small},
            },
        ]
        
        for room_idx, room in enumerate(dual_door_rooms):
            self._regenerate_single_room(grid, to_grid, room, room_idx + 1)
    
    def _regenerate_single_room(self, grid, to_grid, room_config, room_id):
        """重新生成单个房间的势能场"""
        x_min, x_max = room_config['x_range']
        y_min, y_max = room_config['y_range']
        door1_info = room_config['door1']
        door2_info = room_config['door2']
        
        # 确定门所在墙的y坐标和走廊方向
        y_wall = y_min if y_min > 0 else y_max
        corridor_offset = -0.3 if y_min > 0 else 0.3
        seed_offset = 0.1 if y_min > 0 else -0.1
        
        # 计算两个门的中心x坐标
        def get_door_x(pos, width):
            if pos == 'left': return x_min + width / 2.0
            if pos == 'right': return x_max - width / 2.0
            return (x_min + x_max) / 2.0
        
        door1_x = get_door_x(door1_info['pos'], door1_info['width'])
        door2_x = get_door_x(door2_info['pos'], door2_info['width'])
        
        # 在走廊侧采样两个门的势能值
        def sample_door_potential(door_x, door_width):
            potentials = []
            for dx in np.linspace(-door_width/2, door_width/2, 5):
                r, c = to_grid(door_x + dx, y_wall + corridor_offset)
                if 0 <= r < self.dist_map.shape[0] and 0 <= c < self.dist_map.shape[1]:
                    potentials.append(self.dist_map[r, c])
            return np.mean(potentials) if potentials else 0.0
        
        door1_potential = sample_door_potential(door1_x, door1_info['width'])
        door2_potential = sample_door_potential(door2_x, door2_info['width'])
        
        # 使用靠近楼层中心的门的势能（均衡疏散策略）
        unified_potential = door1_potential if abs(door1_x) < abs(door2_x) else door2_potential
        
        # 识别房间内的所有可通行网格
        room_cells = []
        for r in range(self.dist_map.shape[0]):
            for c in range(self.dist_map.shape[1]):
                if grid[r, c] == 0:
                    phys_x, phys_y = self.from_grid_func(r, c)
                    if x_min <= phys_x <= x_max and y_min <= phys_y <= y_max:
                        room_cells.append((r, c))
        
        # 重置房间内势能并设置种子点
        room_cells_set = set(room_cells)
        for r, c in room_cells:
            self.dist_map[r, c] = np.inf
        
        pq = []
        for door_x in [door1_x, door2_x]:
            r, c = to_grid(door_x, y_wall + seed_offset)
            if (r, c) in room_cells_set:
                self.dist_map[r, c] = unified_potential
                heapq.heappush(pq, (unified_potential, r, c))
        
        # Dijkstra扩散（仅在房间内）
        directions = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]
        while pq:
            curr_dist, r, c = heapq.heappop(pq)
            if curr_dist > self.dist_map[r, c]:
                continue
            
            for i, (dr, dc) in enumerate(directions):
                nr, nc = r + dr, c + dc
                if (nr, nc) in room_cells_set:
                    step_cost = self.grid_res * (1.41421356 if i >= 4 else 1.0)
                    nd = curr_dist + step_cost
                    if nd < self.dist_map[nr, nc]:
                        self.dist_map[nr, nc] = nd
                        heapq.heappush(pq, (nd, nr, nc))
    
    def random_agents_floor_plan(self, num_agents):
        self.coordinates = []
        self.colors = []
        self.max_speeds = np.random.random(num_agents) * 0.2 + Max_Speed  # 1.4 ~ 1.6 m/s
        self.goals = [[self.exit1, self.exit2] for _ in range(num_agents)]
        
        # [优化] 初始化容器，防止 reset 时访问空列表
        self.d_prev = []
        self.v_prev = []
        
        # 记录每个智能体所在的房间索引
        self.agent_spawn_zones = []
        
        for i in range(num_agents):
            zone_idx = np.random.randint(0, len(self.spawn_zones))
            zone = self.spawn_zones[zone_idx]
            rand_x = np.random.uniform(zone[0], zone[1])
            rand_y = np.random.uniform(zone[2], zone[3])
            pos = Vector2(rand_x, rand_y)
            
            self.add_agent(pos)
            self.colors.append(np.random.randint(0, 255, 3))
            self.agents_[i].max_speed_ = self.max_speeds[i]
            self.agents_[i].color_ = self.colors[i]
            
            # === d_prev 初始化为标量 ===
            geo_dist = self.get_geo_distance(pos)
            self.d_prev.append(geo_dist) 
            self.v_prev.append(Vector2(0., 0.))
            
            self.coordinates.append(rand_x)
            self.coordinates.append(rand_y)
            self.agent_spawn_zones.append(zone_idx)
            
        self.arrived = [False for _ in range(num_agents)]

        self._cluster_and_assign_groups()

        self._save_original_groups()

        self.current_to_original_idx = {i: i for i in range(num_agents)}

        self.save_agents('agents_info.xls')
    
    def _cluster_and_assign_groups(self):
        """
        按房间对智能体进行K-means聚类分组，并选举Leader
        - 每组4人，剩余智能体单独成组
        - Leader选择依据：距离房门最近
        - Leader颜色：统一红色 [255, 0, 0]
        - Follower颜色：每个组使用不同颜色
        """
        from sklearn.cluster import KMeans
        
        num_agents = len(self.agents_)
        
        # 初始化分组数据结构
        self.groups = []
        self.agent_roles = ['F'] * num_agents  # 默认为Follower
        self.agent_to_group = {}
        self.follower_to_leader = {}
        
        # 为不同组准备颜色方案（预定义6种基础颜色，避免红色系）
        # 使用高对比度的6种基本色：黄、绿、青、蓝、紫、粉
        base_colors_hsv = [
            (30, 255, 255),   # 黄色 (Yellow)
            (60, 255, 220),   # 绿色 (Green)
            (90, 255, 255),   # 青色 (Cyan)
            (120, 255, 255),  # 蓝色 (Blue)
            (150, 255, 220),  # 紫色 (Purple)
            (140, 200, 255),  # 粉色 (Pink)
        ]
        
        group_colors = []
        # 每种基础颜色生成3个亮度变化版本，共支持18组
        for base_hue, base_sat, base_val in base_colors_hsv:
            for brightness_variant in [0, 1, 2]:
                # 调整亮度：明亮、标准、柔和
                if brightness_variant == 0:
                    val = base_val
                    sat = base_sat
                elif brightness_variant == 1:
                    val = max(180, base_val - 40)
                    sat = base_sat
                else:
                    val = base_val
                    sat = max(180, base_sat - 55)
                
                hsv_color = np.uint8([[[base_hue, sat, val]]])
                bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
                rgb_color = np.array([bgr_color[2], bgr_color[1], bgr_color[0]], dtype=np.uint8)
                group_colors.append(rgb_color)
        
        # 按房间分组智能体
        room_agents = {}  # zone_idx -> [agent_indices]
        for i in range(num_agents):
            zone_idx = self.agent_spawn_zones[i]
            if zone_idx not in room_agents:
                room_agents[zone_idx] = []
            room_agents[zone_idx].append(i)
        
        group_id = 0
        
        # 对每个房间内的智能体进行聚类
        for zone_idx, agent_indices in room_agents.items():
            n_agents_in_room = len(agent_indices)
            
            if n_agents_in_room == 0:
                continue
            
            # 获取该房间的房门位置（可能有多个门）
            if zone_idx < len(self.room_door_centers):
                door_centers = self.room_door_centers[zone_idx]
            else:
                # 如果没有记录房门位置，使用房间中心
                zone = self.spawn_zones[zone_idx]
                door_centers = [Vector2((zone[0] + zone[1]) / 2, (zone[2] + zone[3]) / 2)]
            
            # 计算需要的簇数（每组group_size人，向上取整）
            n_clusters = max(1, int(np.ceil(n_agents_in_room / self.group_size)))
            
            if n_agents_in_room <= self.group_size:
                # 人数不足一组，全部作为一个组
                clusters = {0: agent_indices}
            else:
                # 使用K-means聚类
                positions = np.array([
                    [self.agents_[i].position_.x, self.agents_[i].position_.y]
                    for i in agent_indices
                ])
                
                # 确保 n_clusters 不超过样本数
                n_clusters = min(n_clusters, n_agents_in_room)
                
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                labels = kmeans.fit_predict(positions)
                
                # 按簇分组
                clusters = {}
                for idx, label in enumerate(labels):
                    if label not in clusters:
                        clusters[label] = []
                    clusters[label].append(agent_indices[idx])
            
            # 对每个簇选举Leader并建立分组
            for cluster_label, cluster_agents in clusters.items():
                # 选择距离任一房门最近的智能体作为Leader
                def dist_to_nearest_door(i):
                    pos = self.agents_[i].position_
                    # 计算到所有门的距离，取最小值
                    min_dist = float('inf')
                    for door_center in door_centers:
                        dist = np.sqrt((pos.x - door_center.x)**2 + (pos.y - door_center.y)**2)
                        min_dist = min(min_dist, dist)
                    return min_dist
                
                leader_idx = min(cluster_agents, key=dist_to_nearest_door)
                followers = [i for i in cluster_agents if i != leader_idx]
                
                # 更新分组信息
                self.groups.append((leader_idx, followers))
                self.agent_roles[leader_idx] = 'L'
                self.agent_to_group[leader_idx] = group_id
                
                # 设置Leader颜色为红色（统一）
                self.colors[leader_idx] = np.array([255, 0, 0])
                self.agents_[leader_idx].color_ = self.colors[leader_idx]
                
                # 为该组分配一个颜色（不同组不同颜色）
                group_color = group_colors[group_id % len(group_colors)]
                
                for f_idx in followers:
                    self.agent_roles[f_idx] = 'F'
                    self.agent_to_group[f_idx] = group_id
                    self.follower_to_leader[f_idx] = leader_idx
                    # Follower使用该组的颜色
                    self.colors[f_idx] = group_color.copy()
                    self.agents_[f_idx].color_ = self.colors[f_idx]
                
                group_id += 1
        
        # 打印分组统计信息
        num_leaders = sum(1 for r in self.agent_roles if r == 'L')
        num_followers = sum(1 for r in self.agent_roles if r == 'F')
        print(f"Grouping completed: {len(self.groups)} groups, {num_leaders} leaders, {num_followers} followers")
    
    def _save_original_groups(self):
        """保存原始分组信息，用于reset时恢复"""
        self.groups_original = list(self.groups)
        self.agent_roles_original = list(self.agent_roles)
        self.agent_to_group_original = dict(self.agent_to_group)
        self.follower_to_leader_original = dict(self.follower_to_leader)
    
    def _compute_follower_velocity(self, follower_idx):
        """
        计算Follower的跟随速度（社会力模型）
        """
        if follower_idx not in self.follower_to_leader:
            # 孤立Follower，使用势能场引导
            return self._get_potential_velocity(follower_idx)
        
        leader_idx = self.follower_to_leader[follower_idx]
        
        # 检查Leader是否还存在
        if leader_idx >= len(self.agents_) or self.arrived[leader_idx]:
            return self._get_potential_velocity(follower_idx)
        
        follower_pos = self.agents_[follower_idx].position_
        leader_pos = self.agents_[leader_idx].position_
        
        # 计算到Leader的向量和距离
        to_leader = leader_pos - follower_pos
        dist_to_leader = math.sqrt(rvo_math.abs_sq(to_leader))
        
        
        # 获取势能场引导的速度
        potential_vel = self._get_potential_velocity(follower_idx)
        
        if dist_to_leader < 0.01:
            # 几乎重叠，使用势能场
            return potential_vel
        
        # 归一化Leader方向
        leader_direction = rvo_math.normalize(to_leader)
        
        if dist_to_leader > 3.0:
            # 距离太远，加速追赶Leader
            velocity = leader_direction * Max_Speed * 1.1
        elif dist_to_leader < 1.5:
            # 距离太近，减速并偏向势能场方向
            velocity = potential_vel * 0.3
        else:
            # 理想跟随距离，混合策略
            w_leader = 0.7
            w_potential = 0.3
            velocity = (leader_direction * w_leader + 
                       rvo_math.normalize(potential_vel) * w_potential) * Max_Speed
        
        return velocity
    
    def _get_potential_velocity(self, agent_idx):
        """
        根据势能场梯度获取引导速度
        
        通过采样当前位置周围8个方向的势能值，
        选择势能下降最快的方向作为移动方向
        """
        if agent_idx >= len(self.agents_):
            return Vector2(0., 0.)
        
        pos = self.agents_[agent_idx].position_
        current_potential = self.get_geo_distance(pos)
        
        # 如果已经很接近出口，直接朝出口走
        if current_potential < 2.0:
            dists = self.dist_to_goals(pos, self.goals[agent_idx])
            min_dist_idx = np.argmin(dists)
            target = self.goals[agent_idx][min_dist_idx]
            return rvo_math.normalize(target - pos) * Max_Speed
        
        # 采样8个方向的势能值
        sample_distance = 0.5  # 采样距离（米）
        directions = [
            Vector2(1, 0), Vector2(-1, 0), Vector2(0, 1), Vector2(0, -1),  # 四个正方向
            Vector2(0.707, 0.707), Vector2(-0.707, 0.707),  # 四个对角方向
            Vector2(0.707, -0.707), Vector2(-0.707, -0.707)
        ]
        
        best_direction = None
        min_potential = current_potential
        
        for direction in directions:
            sample_pos = pos + direction * sample_distance
            sample_potential = self.get_geo_distance(sample_pos)
            
            # 选择势能最小的方向
            if sample_potential < min_potential:
                min_potential = sample_potential
                best_direction = direction
        
        # 如果找到更好的方向，朝该方向移动
        if best_direction is not None:
            return rvo_math.normalize(best_direction) * Max_Speed
        
        # 如果周围所有方向势能都更高（陷入局部极小值），朝最近的出口走
        dists = self.dist_to_goals(pos, self.goals[agent_idx])
        min_dist_idx = np.argmin(dists)
        target = self.goals[agent_idx][min_dist_idx]
        return rvo_math.normalize(target - pos) * Max_Speed
    
    def _get_followers(self, leader_idx):
        """获取指定Leader的所有Follower索引"""
        for leader, followers in self.groups:
            if leader == leader_idx:
                return followers
        return []
    
    def get_num_leaders(self):
        """返回当前存活的Leader数量"""
        return sum(1 for i, role in enumerate(self.agent_roles) 
                  if role == 'L' and i < len(self.arrived) and not self.arrived[i])
    
    def get_leader_indices(self):
        """返回当前存活的Leader索引列表"""
        return [i for i, role in enumerate(self.agent_roles) 
               if role == 'L' and i < len(self.arrived) and not self.arrived[i]]

    def dist_to_goals(self, pos, goals):
        dists = []
        for i in range(len(goals)):
            goal = goals[i]
            dist = math.sqrt(rvo_math.abs_sq(goal-pos))
            dists.append(dist)
        return dists

    def reset_room(self):
        """
        重置房间，恢复所有智能体到初始状态
        保持原始分组信息不变
        """
        while self.num_agents > 0:
            # 临时禁用delete_agent中的L-F数据同步，因为要整体恢复
            del self.agents_[0]
            del self.goals[0]
            del self.d_prev[0]
            del self.v_prev[0]
            del self.arrived[0]
            
        self.d_prev = [] 
        self.v_prev = []
        self.arrived = [] 
        self.global_time_ = 0
        self.kd_tree_.agents_ = None
        self.kd_tree_.agentTree_ = None
        
        # 恢复原始分组信息
        self.groups = copy.deepcopy(self.groups_original)
        self.agent_roles = copy.deepcopy(self.agent_roles_original)
        self.agent_to_group = copy.deepcopy(self.agent_to_group_original)
        self.follower_to_leader = copy.deepcopy(self.follower_to_leader_original)

        self.current_to_original_idx = {i: i for i in range(glo_num_agents)}

        if not hasattr(self, 'coordinates') or not self.coordinates:
            self.random_agents_floor_plan(glo_num_agents)
        else:
            for i in range(glo_num_agents):
                pos = Vector2(self.coordinates[i*2], self.coordinates[i*2+1])
                self.add_agent(pos)
                self.agents_[i].max_speed_ = Max_Speed
                self.agents_[i].color_ = self.colors[i]
                self.arrived.append(False)
                self.goals.append([self.exit1, self.exit2])
                # === d_prev 为标量 ===
                geo_dist = self.get_geo_distance(pos)
                self.d_prev.append(geo_dist)
                self.v_prev.append(Vector2(0., 0.))

    def set_preferred_velocities(self):
        for i in range(self.num_agents):
            if self.arrived[i]:
                self.set_agent_pref_velocity(i, Vector2(0., 0.))
                continue
            pos = self.agents_[i].position_
            
            # === 确保使用 BFS 标量距离 ===
            curr_geo_dist = self.get_geo_distance(pos)
            self.d_prev[i] = curr_geo_dist 
            self.v_prev[i] = self.agents_[i].velocity_

            # 初始引导方向 (仅用于物理引擎第一帧)
            dists = self.dist_to_goals(pos, self.goals[i])
            min_dist_idx = np.argmin(dists)
            target = self.goals[i][min_dist_idx]
            g_heading = rvo_math.normalize(target - pos) * Max_Speed
            self.set_agent_pref_velocity(i, g_heading)

    def reached_goal(self):
        total_reached = True
        index = 0
        limit_x = Floor_L / 2.0  # 25.0
        limit_y = Floor_W / 2.0  # 10.0
        
        while index < self.num_agents:
            if self.arrived[index] is True:
                index += 1
                continue
                
            pos = self.agents_[index].position_
            is_inside = (pos.x > -limit_x) and \
                        (pos.x < limit_x) and \
                        (pos.y > -limit_y)
            
            if not is_inside:
                self.arrived[index] = True
            else:
                self.arrived[index] = False
                total_reached = False
            
            index += 1
        return total_reached

    def get_states(self, save_screenshots=False):
        """
        生成观测图像，只为Leader生成
        
        Returns:
            self.states_ext: 只包含Leader的观测图像数组
        """
        self.states_ext = []
        img_1 = cv2.imread('screenshots/background.png')
        if img_1 is None: 
            self._redraw_background()
            img_1 = cv2.imread('screenshots/background.png')

        binary_img = self.draw(img_1, binary_=True)
        
        if save_screenshots is True:
            img_2 = cv2.imread('screenshots/background_white.png')
            rbg_img = self.draw(img_2, binary_=False)
            cv2.imwrite('screenshots/simulation/frame' + str(self.cur_step)+'.png', rbg_img)

        # 只为Leader生成观测图像
        for i in range(self.num_agents):
            # 跳过Follower，只处理Leader
            if i < len(self.agent_roles) and self.agent_roles[i] != 'L':
                continue
                
            target_img = copy.deepcopy(binary_img)
            target_img = self.draw_circle(target_img, i, True, (250, 250, 250))
            target_img = cv2.cvtColor(target_img, cv2.COLOR_RGB2GRAY)
            # Resize
            target_img = cv2.resize(target_img, (img_w, img_h), interpolation=cv2.INTER_AREA)
            self.states_ext.append(target_img)
            
        self.states_ext = np.array(self.states_ext)
        if len(self.states_ext) > 0:
            self.states_ext = (self.states_ext - self.states_ext.mean()) / (self.states_ext.std() + 1e-5)
        del img_1
        del binary_img
        if save_screenshots is True:
            del img_2
            del rbg_img

    def delete_agent(self, i):
        del self.agents_[i]
        del self.goals[i]
        del self.d_prev[i]
        del self.v_prev[i]
        del self.arrived[i]

        deleted_role = self.agent_roles[i] if i < len(self.agent_roles) else 'F'
        if i < len(self.agent_roles):
            del self.agent_roles[i]

        if hasattr(self, 'current_to_original_idx'):
            if i in self.current_to_original_idx:
                del self.current_to_original_idx[i]
            new_mapping = {}
            for curr_idx, orig_idx in self.current_to_original_idx.items():
                new_curr_idx = curr_idx - 1 if curr_idx > i else curr_idx
                new_mapping[new_curr_idx] = orig_idx
            self.current_to_original_idx = new_mapping

        if i in self.agent_to_group:
            del self.agent_to_group[i]
        new_agent_to_group = {}
        for agent_idx, group_id in self.agent_to_group.items():
            new_idx = agent_idx - 1 if agent_idx > i else agent_idx
            new_agent_to_group[new_idx] = group_id
        self.agent_to_group = new_agent_to_group

        if i in self.follower_to_leader:
            del self.follower_to_leader[i]
        new_follower_to_leader = {}
        for follower_idx, leader_idx in self.follower_to_leader.items():
            new_follower_idx = follower_idx - 1 if follower_idx > i else follower_idx
            new_leader_idx = leader_idx - 1 if leader_idx > i else leader_idx
            if leader_idx != i and new_follower_idx >= 0 and new_leader_idx >= 0:
                new_follower_to_leader[new_follower_idx] = new_leader_idx
        self.follower_to_leader = new_follower_to_leader

        new_groups = []
        for leader_idx, follower_list in self.groups:
            if leader_idx == i:
                continue
            new_leader_idx = leader_idx - 1 if leader_idx > i else leader_idx
            new_followers = []
            for f_idx in follower_list:
                if f_idx == i:
                    continue
                new_f_idx = f_idx - 1 if f_idx > i else f_idx
                new_followers.append(new_f_idx)
            if len(new_followers) > 0 or deleted_role != 'L':
                new_groups.append((new_leader_idx, new_followers))
        self.groups = new_groups

    def get_rewards(self):
        """
        计算奖励，只为Leader计算
        
        Leader的奖励包括:
        1. 进度奖励: 基于geo_distance变化
        2. 团队凝聚力奖励: Follower与Leader距离越近奖励越高
        
        Returns:
            rewards: 只包含Leader的奖励列表
        """
        rewards = []

        w_prog = 20.0
        w_step = 1.5
        w_dens = 0.1
        w_cohesion = 1.5  # 团队凝聚力奖励权重

        for i in range(self.num_agents):
            # 跳过Follower，只处理Leader
            if i < len(self.agent_roles) and self.agent_roles[i] != 'L':
                continue
                
            if self.arrived[i]:
                rewards.append(0.0)
                continue

            agent = self.agents_[i]
            neighbor_dist = agent.neighbor_dist_
            neighbors = agent.agent_neighbors_

            # 1. 进度奖励
            curr_dist = self.get_geo_distance(agent.position_)
            prev_dist = self.d_prev[i]

            addict_curr = 1.0 - curr_dist ** 0.5
            addict_prev = 1.0 - prev_dist ** 0.5
            addict_reward = addict_curr - addict_prev

            density_penalty = 0.0
            for distSq, other_agent in neighbors:
                density_penalty += math.exp( - distSq / neighbor_dist ** 2)

            reward = w_prog * addict_reward - w_step - w_dens * density_penalty
            
            # 2. 团队凝聚力奖励
            followers = self._get_followers(i)
            if len(followers) > 0:
                total_dist = 0.0
                leader_pos = agent.position_
                for f_idx in followers:
                    if f_idx < self.num_agents and not self.arrived[f_idx]:
                        follower_pos = self.agents_[f_idx].position_
                        dist = np.sqrt((leader_pos.x - follower_pos.x)**2 + 
                                       (leader_pos.y - follower_pos.y)**2)
                        total_dist += dist
                avg_dist = total_dist / len(followers)
                # 距离越近奖励越高，理想距离约1.5m
                cohesion_reward = max(0, 1.0 - avg_dist / 5.0)  # 5m以内有正奖励
                reward += w_cohesion * cohesion_reward

            rewards.append(reward)
            self.d_prev[i] = curr_dist
            self.v_prev[i] = agent.velocity_

        return rewards

    def draw(self, img, binary_=False):
        for i in range(self.num_agents):
            if not self.arrived[i]:
                img = self.draw_circle(img, i, binary_=binary_)
        return img
    
    def draw_circle(self, img, index, binary_=False, color=(100, 100, 100)):
        if index >= len(self.agents_): return img
        agent = self.agents_[index]
        # 非二值图模式使用agent的颜色（Leader红色，Follower黑色）
        if binary_ is False:
            agent_color = agent.color_
            color = (int(agent_color[2]), int(agent_color[1]), int(agent_color[0]))
        pos = agent.position_
        phys_radius = agent.radius_ 
        # 像素半径 = 物理半径 * 比例 (乘法)
        screen_radius = int(phys_radius * self.view.scale_x)
        visual_radius = max(screen_radius, 2)
        pos_screen = self.view.map_to_screen(pos)
        cv2.circle(img, (pos_screen[0], pos_screen[1]), visual_radius, color, -1)
        return img

    def draw_polygon(self, img, black_walls=False):
        for wall in self.walls:
            pts = []
            for p in wall:
                pts.append(self.view.map_to_screen(p))
            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(img, [pts], (100, 100, 100) if not black_walls else (0, 0, 0))
        return img

    def clear_images(self):
        path = os.getcwd() + '/screenshots/simulation'
        if not os.path.exists(path): os.makedirs(path)
        for f in os.listdir(path):
            if f.endswith('.png'):
                try: os.remove(os.path.join(path, f))
                except OSError: pass

    def save_agents(self, filename):
        try:
            xldoc = Workbook()
            sheet1 = xldoc.add_sheet('Agents_Info', cell_overwrite_ok=True)
            # 扩展表头：添加分组信息列
            headers = ['Agent', 'Position', 'Color', 'Max_Speed', 'Role', 'GroupID', 'LeaderIdx', 'SpawnZone']
            for header, col in zip(headers, range(len(headers))):
                sheet1.write(0, col, header)
            
            for i in range(len(self.colors)):
                pos_str = f"{self.coordinates[i*2]},{self.coordinates[i*2+1]}"
                color_str = f"{self.colors[i][0]},{self.colors[i][1]},{self.colors[i][2]}"
                
                # 获取分组信息
                role = self.agent_roles[i] if i < len(self.agent_roles) else 'F'
                group_id = self.agent_to_group.get(i, -1)
                leader_idx = self.follower_to_leader.get(i, -1) if role == 'F' else i
                spawn_zone = self.agent_spawn_zones[i] if hasattr(self, 'agent_spawn_zones') and i < len(self.agent_spawn_zones) else -1
                
                sheet1.write(i+1, 0, str(i))
                sheet1.write(i+1, 1, pos_str)
                sheet1.write(i+1, 2, color_str)
                sheet1.write(i+1, 3, str(self.max_speeds[i]))
                sheet1.write(i+1, 4, role)
                sheet1.write(i+1, 5, str(group_id))
                sheet1.write(i+1, 6, str(leader_idx))
                sheet1.write(i+1, 7, str(spawn_zone))
            xldoc.save(filename)
            print(f"Agents info saved to {filename}")
        except Exception as e:
            print(f"Error saving agents: {e}")

    def read_agents_from_file(self, filename):
        try:
            if not os.path.exists(filename):
                print(f"File {filename} not found, generating random agents.")
                self.random_agents_floor_plan(glo_num_agents)
                return

            wb = xlrd.open_workbook(filename)
            sheet = wb.sheet_by_index(0)

            # [优化] 安全清空
            self.coordinates = []
            self.colors = []
            self.max_speeds = []
            self.goals = []
            self.d_prev = []
            self.v_prev = []
            self.arrived = []
            
            # 分组数据结构
            self.agent_roles = []
            self.agent_to_group = {}
            self.follower_to_leader = {}
            self.agent_spawn_zones = []
            groups_dict = {}  # group_id -> (leader_idx, [follower_indices])
            
            # 检查是否有分组列（兼容旧版文件）
            has_group_info = sheet.ncols >= 7
            
            for i in range(1, sheet.nrows):
                pos_str = sheet.cell_value(i, 1).split(',')
                color_str = sheet.cell_value(i, 2).split(',')
                max_speed = float(sheet.cell_value(i, 3))

                pos = Vector2(float(pos_str[0]), float(pos_str[1]))
                
                self.add_agent(pos)
                self.agents_[i-1].max_speed_ = max_speed
                
                self.coordinates.extend([pos.x, pos.y])
                self.max_speeds.append(max_speed)
                
                self.goals.append([self.exit1, self.exit2])
                self.arrived.append(False)
                
                # BFS 距离
                geo_dist = self.get_geo_distance(pos)
                self.d_prev.append(geo_dist)
                self.v_prev.append(Vector2(0., 0.))
                
                agent_idx = i - 1
                
                if has_group_info:
                    # 读取分组信息
                    role = str(sheet.cell_value(i, 4)) if sheet.ncols > 4 else 'F'
                    group_id = int(float(sheet.cell_value(i, 5))) if sheet.ncols > 5 else -1
                    leader_idx = int(float(sheet.cell_value(i, 6))) if sheet.ncols > 6 else -1
                    spawn_zone = int(float(sheet.cell_value(i, 7))) if sheet.ncols > 7 else -1
                    
                    self.agent_roles.append(role)
                    self.agent_to_group[agent_idx] = group_id
                    self.agent_spawn_zones.append(spawn_zone)
                    
                    if role == 'F' and leader_idx >= 0:
                        self.follower_to_leader[agent_idx] = leader_idx
                    
                    # 构建groups字典
                    if group_id not in groups_dict:
                        groups_dict[group_id] = {'leader': None, 'followers': []}
                    if role == 'L':
                        groups_dict[group_id]['leader'] = agent_idx
                    else:
                        groups_dict[group_id]['followers'].append(agent_idx)
                    
                    # 设置颜色：Leader红色，Follower使用组颜色
                    if role == 'L':
                        color = np.array([255, 0, 0])
                    else:
                        # Follower使用预定义的组颜色（6种基础色 x 3种亮度）
                        base_colors_hsv = [
                            (30, 255, 255), (60, 255, 220), (90, 255, 255),
                            (120, 255, 255), (150, 255, 220), (140, 200, 255)
                        ]
                        base_idx = group_id % 6
                        brightness_variant = (group_id // 6) % 3
                        base_hue, base_sat, base_val = base_colors_hsv[base_idx]
                        
                        if brightness_variant == 0:
                            val, sat = base_val, base_sat
                        elif brightness_variant == 1:
                            val, sat = max(180, base_val - 40), base_sat
                        else:
                            val, sat = base_val, max(180, base_sat - 55)
                        
                        hsv_color = np.uint8([[[base_hue, sat, val]]])
                        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
                        color = np.array([bgr_color[2], bgr_color[1], bgr_color[0]], dtype=np.uint8)
                else:
                    color = np.array([int(c) for c in color_str])
                
                self.colors.append(color)
                self.agents_[agent_idx].color_ = color
            
            # 从groups_dict构建groups列表
            if has_group_info:
                self.groups = []
                for group_id in sorted(groups_dict.keys()):
                    group_info = groups_dict[group_id]
                    if group_info['leader'] is not None:
                        self.groups.append((group_info['leader'], group_info['followers']))
                
                # 保存原始分组信息用于reset
                self._save_original_groups()
                
                num_leaders = sum(1 for r in self.agent_roles if r == 'L')
                num_followers = sum(1 for r in self.agent_roles if r == 'F')
                print(f'Successfully loaded {len(self.colors)} agents with {len(self.groups)} groups ({num_leaders} leaders, {num_followers} followers) from {filename}')
            else:
                # 旧版文件无分组信息，执行聚类
                print(f'Loaded {len(self.colors)} agents from {filename} (no group info, clustering...)')
                self._cluster_and_assign_groups()
                self._save_original_groups()
                # 重新保存以包含分组信息
                self.save_agents(filename)
                
        except Exception as e:
            print(f"Error reading agents file: {e}")
            self.random_agents_floor_plan(glo_num_agents)
    
    @staticmethod
    def action_to_vector_discrete(direction):
        speed = Max_Speed
        if direction == Direction.Forward.value: return Vector2(0, 1) * speed
        if direction == Direction.Backward.value: return Vector2(0, -1) * speed
        if direction == Direction.Right.value: return Vector2(1, 0) * speed
        if direction == Direction.Left.value: return Vector2(-1, 0) * speed
        
        val = 0.7071
        if direction == Direction.FR.value: return Vector2(val, val) * speed
        if direction == Direction.FL.value: return Vector2(-val, val) * speed
        if direction == Direction.BR.value: return Vector2(val, -val) * speed
        if direction == Direction.BL.value: return Vector2(-val, -val) * speed
        return Vector2(0, 0)
    
    @staticmethod
    def display(save_as_video=False):
        path = os.getcwd() + '/screenshots/simulation'
        if not os.path.exists(path): return
        files = [f for f in os.listdir(path) if f.endswith('.png')]
        try: files.sort(key=lambda f: int(f.replace('frame', '').replace('.png', '')))
        except ValueError: files.sort()
        if not files: return

        out = None
        if save_as_video:
            video_dir = os.getcwd() + '/screenshots/videos'
            if not os.path.exists(video_dir): os.makedirs(video_dir)
            path_video = os.path.join(video_dir, f'PanicSim-{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}.mp4')
            out = cv2.VideoWriter(path_video, cv2.VideoWriter_fourcc(*'mp4v'), 10, (width, height))

        if getattr(PanicEnv, 'render_enabled', True):
            cv2.namedWindow('Simulation', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Simulation', width, height)

        for filename in files:
            img = cv2.imread(os.path.join(path, filename))
            if img is None: continue
            if getattr(PanicEnv, 'render_enabled', True):
                cv2.imshow('Simulation', img)
                if cv2.waitKey(20) & 0xFF == ord('q'): break
            if out: out.write(img)

        if out: out.release()
        if getattr(PanicEnv, 'render_enabled', True): cv2.destroyAllWindows()
        
    def visualize_potential_field(self, filename='potential_field.png'):
        """
        可视化 BFS 势能场并保存为热力图。
        颜色含义:
        - 深蓝/冷色: 距离出口近 (Low Potential)
        - 红色/暖色: 距离出口远 (High Potential)
        - 黑色: 墙壁/不可达区域
        """
        if not hasattr(self, 'dist_map'):
            print("Distance map not found. Cannot visualize.")
            return

        # 1. 拷贝数据以免影响原始计算
        d_map = self.dist_map.copy()
        
        # 2. 区分墙壁和可行走区域
        max_val = np.max(d_map)
        wall_threshold = max_val - 2.0 
        wall_mask = d_map > wall_threshold
        
        # 3. 归一化可行走区域 (0-255) 用于颜色映射
        walkable_max = d_map[~wall_mask].max() if (~wall_mask).any() else 1.0
        norm_map = np.clip(d_map, 0, walkable_max)
        norm_map = cv2.normalize(norm_map, None, 0, 255, cv2.NORM_MINMAX)
        norm_map = np.uint8(norm_map)

        # 4. 应用热力图颜色 (JET Colormap)
        heatmap = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)

        # 5. 将墙壁涂黑
        heatmap[wall_mask] = [0, 0, 0]

        # 6. 调整大小以匹配渲染窗口 - 使用线性插值保持平滑
        # 确保与背景图使用相同的分辨率
        heatmap_resized = cv2.resize(heatmap, (width, height), interpolation=cv2.INTER_LINEAR)

        # 8. 保存
        path = os.getcwd() + '/screenshots'
        if not os.path.exists(path):
            os.makedirs(path)
        full_path = os.path.join(path, filename)
        cv2.imwrite(full_path, heatmap_resized)
        print(f"Potential Field Heatmap saved to: {full_path}")
        
        # 9. 生成网格形式的可视化
        # self.visualize_dist_map_grid()
    
    def visualize_dist_map_grid(self, filename='dist_map_grid.png', show_values=True, grid_size_factor=20):
        """
        以网格形式可视化 dist_map，显示每个网格的具体数值。
        
        参数:
        - filename: 保存的文件名
        - show_values: 是否在网格中显示数值
        - grid_size_factor: 每个网格的像素大小
        """
        if not hasattr(self, 'dist_map'):
            print("Distance map not found. Cannot visualize grid.")
            return
        
        d_map = self.dist_map.copy()
        h_grid, w_grid = d_map.shape
        
        # 创建一个放大的图像，每个网格占据多个像素
        cell_size = grid_size_factor
        img_height = h_grid * cell_size
        img_width = w_grid * cell_size
        
        # 创建彩色图像
        grid_img = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        
        # 获取墙壁掩码
        max_val = np.max(d_map)
        wall_threshold = max_val - 2.0
        wall_mask = d_map > wall_threshold
        
        # 归一化距离值用于颜色映射
        walkable_max = d_map[~wall_mask].max() if (~wall_mask).any() else 1.0
        
        # 遍历每个网格
        for r in range(h_grid):
            for c in range(w_grid):
                dist_val = d_map[r, c]
                
                # 计算像素坐标
                y1 = r * cell_size
                y2 = (r + 1) * cell_size
                x1 = c * cell_size
                x2 = (c + 1) * cell_size
                
                if wall_mask[r, c]:
                    # 墙壁显示为黑色
                    color = (0, 0, 0)
                else:
                    # 根据距离值着色 (蓝色=近，红色=远)
                    norm_val = dist_val / walkable_max
                    # 使用HSV颜色空间，从蓝色(240)到红色(0)
                    hue = int((1 - norm_val) * 240)  # 240=蓝色, 0=红色
                    hsv = np.uint8([[[hue, 255, 200]]])
                    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                    color = tuple(map(int, bgr[0][0]))
                
                # 填充网格
                cv2.rectangle(grid_img, (x1, y1), (x2, y2), color, -1)
                
                # 绘制网格线
                cv2.rectangle(grid_img, (x1, y1), (x2, y2), (128, 128, 128), 1)
                
                # 显示数值
                if show_values and cell_size >= 15:  # 只在网格足够大时显示数值
                    if wall_mask[r, c]:
                        text = "W"
                        text_color = (100, 100, 100)
                    elif dist_val == 0.0:
                        text = "0"
                        text_color = (255, 255, 255)
                    else:
                        text = f"{dist_val:.1f}"
                        text_color = (255, 255, 255)
                    
                    # 计算文本大小并居中
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.3 if cell_size < 25 else 0.4
                    thickness = 1
                    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
                    text_x = x1 + (cell_size - text_w) // 2
                    text_y = y1 + (cell_size + text_h) // 2
                    cv2.putText(grid_img, text, (text_x, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)
        
        # 添加标题和图例
        header_height = 60
        footer_height = 40
        final_img = np.ones((img_height + header_height + footer_height, img_width, 3), dtype=np.uint8) * 255
        final_img[header_height:header_height+img_height, :] = grid_img
        
        # 添加标题
        title = f"Distance Map Grid ({h_grid}x{w_grid})"
        cv2.putText(final_img, title, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
        
        # 添加统计信息
        valid_vals = d_map[~wall_mask]
        if len(valid_vals) > 0:
            info = f"Min: {valid_vals.min():.2f}m | Max: {valid_vals.max():.2f}m | Mean: {valid_vals.mean():.2f}m"
            cv2.putText(final_img, info, (10, img_height + header_height + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        
        # 保存图像
        path = os.getcwd() + '/screenshots'
        if not os.path.exists(path):
            os.makedirs(path)
        full_path = os.path.join(path, filename)
        cv2.imwrite(full_path, final_img)
        print(f"Distance Map Grid saved to: {full_path}")
        print(f"Grid shape: {h_grid} rows x {w_grid} columns")
        print(f"Cell size: {cell_size} pixels")