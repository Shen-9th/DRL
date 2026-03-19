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
    def __init__(self, num_agents=30, load_agents=True, read_agents=False, action_repeat=4, render=True, file_num=1):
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
        
        self.spawn_zones = [] # 用于存储合法的生成区域
        self.setup_scenario(num_agents, load_agents=load_agents, read_agents=read_agents, file_num=file_num)
        self.cur_step = 0

    def setup_scenario(self, num_agents, load_agents=False, read_agents=False, file_num=1):
        self.phys_dt = 0.25 # 真实物理移动时间步长，需要短一点，不然rvo一步跨太远容易穿墙
        self.set_time_step(self.phys_dt)
        
        # RVO 参数设置
        neighbor_dist = 2.0
        max_neighbors = 5
        time_horizon = 2.5
        time_horizon_obst = 2.5

        self.set_agent_defaults(neighbor_dist, max_neighbors, time_horizon, time_horizon_obst,
                                Radius, Max_Speed, Vector2(0., 0.))
        
        # 初始化楼层平面图
        extent = (-100., -100., 100., 100.)
        extent = self.init_floor_plan(num_agents, load_agents, read_agents, file_num)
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
        # 0. 删除到达agent
        index = 0
        while index < self.num_agents:
            if self.arrived[index] is True:
                self.delete_agent(index)
            else:
                index += 1
        num_agents = self.num_agents
        
        for i in range(num_agents):
            if self.arrived[i]:
                continue

            v_rl = PanicEnv.action_to_vector_discrete(actions[i])
            self.set_agent_pref_velocity(i, v_rl)

        # rl感知时间步长 = 0.5s
        sub_steps = int(0.5 / self.phys_dt)
        for _ in range(sub_steps):
            self.simulate()
        
        # 3. 结算
        end = self.reached_goal()
        self.get_states(save_screenshots)
        rewards = self.get_rewards()
        dones = self.arrived
        end = True if self.cur_step > max_steps else end
        self.cur_step += 1
        
        return self.states_ext, rewards, dones, end

    def init_floor_plan(self, num_agents, load_agents=True, read_agents=False, file_num=1):
        """
        初始化楼层平面图
        
        布局说明：
        - 50m×20m 内部空间，外墙厚0.8m，内墙厚0.4m
        - 5条垂直墙(X: -18.8, -12.4, 0, 12.4, 18.8)分隔出6个区域
        - 上侧5个房间 + 下侧5个房间，左下角和右上角为开放区
        """
        self.walls = []
        
        # ========== 基础参数 ==========
        half_L = Floor_L / 2.0 #25.0
        half_W = Floor_W / 2.0 #10.0
        half_corr = Corr_W / 2.0 #2.0
        half_exit = Exit_W / 2.0 #1.5
        bot_exit_x = -22.0  # 底部出口中心X坐标

        JOIN_EPS = 1e-2  # 1cm，用于墙壁安全边界

        
        # 辅助函数：添加矩形墙
        def add_wall_rect(cx, cy, w, h):
            """在中心点(cx,cy)处添加宽w高h的矩形墙"""
            half_w, half_h = w / 2.0, h / 2.0
            wall = [
                Vector2(cx - half_w, cy - half_h),  # 左下
                Vector2(cx + half_w, cy - half_h),  # 右下
                Vector2(cx + half_w, cy + half_h),  # 右上
                Vector2(cx - half_w, cy + half_h)   # 左上
            ]
            self.walls.append(wall)
            self.add_obstacle(wall)
        
        # ========== 第一部分：外墙系统 (7处) ==========
        # 1. 顶部外墙 (完整无开口)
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

        # === 6. 生成距离场 ===
        self.generate_distance_map()

        # === 7. Agent 初始化 ===
        if read_agents:
            self.read_agents_from_file(f'agents_info/{num_agents}agents_info_{file_num}.xls')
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
            
        self.visualize_potential_field()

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
        self.max_speeds = np.random.random(num_agents) * 2. + Max_Speed
        self.goals = [[self.exit1, self.exit2] for _ in range(num_agents)]
        
        # [优化] 初始化容器，防止 reset 时访问空列表
        self.d_prev = []
        self.v_prev = []
        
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
            
        self.arrived = [False for _ in range(num_agents)]
        self.save_agents('agents_info.xls')

    def dist_to_goals(self, pos, goals):
        dists = []
        for i in range(len(goals)):
            goal = goals[i]
            dist = math.sqrt(rvo_math.abs_sq(goal-pos))
            dists.append(dist)
        return dists

    def reset_room(self):
        while self.num_agents > 0:
            self.delete_agent(0)
            
        self.d_prev = [] 
        self.v_prev = []
        self.arrived = [] 
        self.global_time_ = 0
        self.kd_tree_.agents_ = None
        self.kd_tree_.agentTree_ = None
        
        # 重新生成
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

        for i in range(self.num_agents):
            target_img = copy.deepcopy(binary_img)
            target_img = self.draw_circle(target_img, i, True, (250, 250, 250))
            # if i == 0:
            #     cv2.imwrite('screenshots/train/frame' + str(self.cur_step)+'_.png', target_img)
            target_img = cv2.cvtColor(target_img, cv2.COLOR_RGB2GRAY)
            # Resize
            target_img = cv2.resize(target_img, (img_w, img_h), interpolation=cv2.INTER_AREA)
            self.states_ext.append(target_img)
            
        self.states_ext = np.array(self.states_ext)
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

    def get_rewards(self):
        rewards = [0.0 for _ in range(self.num_agents)]

        w_prog = 25.0
        w_step = 1.0
        w_dens = 0.1

        for i in range(self.num_agents):
            if self.arrived[i]:
                continue

            agent = self.agents_[i]
            neighbor_dist = agent.neighbor_dist_
            neighbors = agent.agent_neighbors_

            curr_dist = self.get_geo_distance(agent.position_)
            prev_dist = self.d_prev[i]

            addict_curr = 1.0 - curr_dist ** 0.5
            addict_prev = 1.0 - prev_dist ** 0.5
            addict_reward = addict_curr - addict_prev

            density_penalty = 0.0
            for distSq, other_agent in neighbors:
                density_penalty += math.exp( - distSq / neighbor_dist ** 2)

            reward = w_prog * addict_reward - w_step - w_dens * density_penalty

            rewards[i] = reward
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
        # color = agent.color_.tolist() if binary_ is False else color
        color = (0, 0, 0) if binary_ is False else color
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
            for header, col in zip(['Agent', 'Position', 'Color', 'Max_Speed'], range(4)):
                sheet1.write(0, col, header)
            
            for i in range(len(self.colors)):
                pos_str = f"{self.coordinates[i*2]},{self.coordinates[i*2+1]}"
                color_str = f"{self.colors[i][0]},{self.colors[i][1]},{self.colors[i][2]}"
                sheet1.write(i+1, 0, str(i))
                sheet1.write(i+1, 1, pos_str)
                sheet1.write(i+1, 2, color_str)
                sheet1.write(i+1, 3, str(self.max_speeds[i]))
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
            
            for i in range(1, sheet.nrows):
                pos_str = sheet.cell_value(i, 1).split(',')
                color_str = sheet.cell_value(i, 2).split(',')
                max_speed = float(sheet.cell_value(i, 3))

                pos = Vector2(float(pos_str[0]), float(pos_str[1]))
                color = np.array([int(c) for c in color_str])
                
                self.add_agent(pos)
                self.agents_[i-1].max_speed_ = max_speed
                self.agents_[i-1].color_ = color
                
                self.coordinates.extend([pos.x, pos.y])
                self.colors.append(color)
                self.max_speeds.append(max_speed)
                
                self.goals.append([self.exit1, self.exit2])
                self.arrived.append(False)
                
                # BFS 距离
                geo_dist = self.get_geo_distance(pos)
                self.d_prev.append(geo_dist)
                self.v_prev.append(Vector2(0., 0.))
                
            print(f'Successfully loaded {len(self.colors)} agents from {filename}')
        except Exception:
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