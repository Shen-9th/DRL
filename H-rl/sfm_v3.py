import pygame
import numpy as np
import random
import math
import matplotlib.pyplot as plt


# ==========================================
# 1. 配置参数
# ==========================================
class Config:
    SIM_WIDTH = 600
    PANEL_WIDTH = 220  # 稍微加宽以容纳输入框
    SCREEN_HEIGHT = 600
    FPS = 60
    PIXELS_PER_METER = 20

    # 物理参数
    AGENT_RADIUS = 0.35
    AGENT_MASS = 80.0
    DESIRED_SPEED = 1.5
    RELAXATION_TIME = 0.5

    # 颜色定义
    COLOR_BG = (255, 255, 255)
    COLOR_PANEL = (240, 240, 240)
    COLOR_TEXT = (0, 0, 0)
    COLOR_INPUT_BG = (255, 255, 255)
    COLOR_INPUT_BORDER_ACTIVE = (0, 0, 255)
    COLOR_INPUT_BORDER_INACTIVE = (100, 100, 100)


# ==========================================
# 2. 基础类 (Agent, Obstacle)
# ==========================================
def normalize(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


class Agent:
    def __init__(self, pos, agent_id):
        self.id = agent_id
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.zeros(2, dtype=np.float64)
        self.acc = np.zeros(2, dtype=np.float64)
        self.radius = Config.AGENT_RADIUS
        self.mass = Config.AGENT_MASS
        self.desired_speed = Config.DESIRED_SPEED + random.uniform(-0.3, 0.3)
        self.color = (random.randint(0, 100), random.randint(100, 200), random.randint(150, 255))
        self.history = []
        self.finished = False

    def update(self, dt, target, obstacles, agents):
        if self.finished: return

        # 1. 驱动力
        direction = normalize(target - self.pos)
        f_drive = self.mass * (direction * self.desired_speed - self.vel) / Config.RELAXATION_TIME

        # 2. 障碍物斥力
        f_wall = np.zeros(2)
        for obs in obstacles:
            closest = obs.closest_point(self.pos)
            diff = self.pos - closest
            dist = np.linalg.norm(diff)
            n_ij = normalize(diff)
            overlap = self.radius - dist
            f_wall += 2000 * math.exp((self.radius - dist) / 0.08) * n_ij
            if overlap > 0:
                f_wall += 120000 * overlap * n_ij

        # 3. 智能体间斥力
        f_agent = np.zeros(2)
        for other in agents:
            if other.id == self.id or other.finished: continue
            diff = self.pos - other.pos
            dist = np.linalg.norm(diff)
            n_ij = normalize(diff)
            overlap = (self.radius + other.radius) - dist
            f_agent += 2000 * math.exp(overlap / 0.08) * n_ij
            if overlap > 0:
                f_push = 120000 * overlap * n_ij
                t_ij = np.array([-n_ij[1], n_ij[0]])
                dv = other.vel - self.vel
                vt = np.dot(dv, t_ij)
                f_fric = 240000 * overlap * vt * t_ij
                f_agent += f_push + f_fric

        self.acc = (f_drive + f_wall + f_agent) / self.mass
        self.vel += self.acc * dt
        if np.linalg.norm(self.vel) > 5.0: self.vel = normalize(self.vel) * 5.0
        self.pos += self.vel * dt

        if len(self.history) == 0 or np.linalg.norm(self.pos - self.history[-1]) > 0.15:
            self.history.append(self.pos.copy())
            if len(self.history) > 150: self.history.pop(0)


class Obstacle:
    def __init__(self, x, y, w, h):
        self.rect = pygame.Rect(x, y, w, h)
        self.x_m = x / Config.PIXELS_PER_METER
        self.y_m = y / Config.PIXELS_PER_METER
        self.w_m = w / Config.PIXELS_PER_METER
        self.h_m = h / Config.PIXELS_PER_METER

    def closest_point(self, pos):
        cx = max(self.x_m, min(pos[0], self.x_m + self.w_m))
        cy = max(self.y_m, min(pos[1], self.y_m + self.h_m))
        return np.array([cx, cy])


# ==========================================
# 3. UI 组件 (Button, InputBox)
# ==========================================
class Button:
    def __init__(self, x, y, w, h, text, font, action_func):
        self.rect = pygame.Rect(x, y, w, h)
        self.text = text
        self.font = font
        self.action_func = action_func
        self.hover = False

    def draw(self, screen):
        color = (200, 200, 200) if not self.hover else (170, 170, 170)
        pygame.draw.rect(screen, color, self.rect, border_radius=5)
        pygame.draw.rect(screen, (50, 50, 50), self.rect, 1, border_radius=5)
        txt = self.font.render(self.text, True, (0, 0, 0))
        screen.blit(txt, txt.get_rect(center=self.rect.center))

    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.hover = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if self.hover and event.button == 1:
                self.action_func()


class InputBox:
    def __init__(self, x, y, w, h, font, initial_text='50'):
        self.rect = pygame.Rect(x, y, w, h)
        self.color = Config.COLOR_INPUT_BORDER_INACTIVE
        self.text = initial_text
        self.font = font
        self.active = False

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
            self.color = Config.COLOR_INPUT_BORDER_ACTIVE if self.active else Config.COLOR_INPUT_BORDER_INACTIVE
        if event.type == pygame.KEYDOWN:
            if self.active:
                if event.key == pygame.K_RETURN:
                    pass  # Enter的处理交给外部按钮
                elif event.key == pygame.K_BACKSPACE:
                    self.text = self.text[:-1]
                else:
                    # 只允许输入数字
                    if event.unicode.isdigit():
                        self.text += event.unicode

    def draw(self, screen):
        pygame.draw.rect(screen, Config.COLOR_INPUT_BG, self.rect)
        txt_surface = self.font.render(self.text, True, (0, 0, 0))
        screen.blit(txt_surface, (self.rect.x + 5, self.rect.y + 5))
        pygame.draw.rect(screen, self.color, self.rect, 2)

    def get_value(self):
        try:
            val = int(self.text)
            return max(1, min(val, 500))  # 限制范围 1~500
        except ValueError:
            return 50  # 默认值


# ==========================================
# 4. 仿真主程序
# ==========================================
class SimulationApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((Config.SIM_WIDTH + Config.PANEL_WIDTH, Config.SCREEN_HEIGHT))
        pygame.display.set_caption("人群疏散仿真 - 数据分析版")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("SimHei", 18)

        # 状态变量
        self.is_running = False
        self.finished_once = False  # 标记是否已经完成并弹窗过
        self.show_traj = True
        self.time_elapsed = 0.0
        self.total_agents = 0
        self.remaining_agents = 0

        # 数据记录 (用于绘图)
        self.record_time = []
        self.record_evacuated = []

        self.agents = []
        self.obstacles = []
        self.target = np.array([0, 0])

        self.init_ui()
        self.reset_env()  # 初始加载

    def init_ui(self):
        x_base = Config.SIM_WIDTH + 15
        w_btn = Config.PANEL_WIDTH - 30

        # 输入框标签
        self.lbl_input = self.font.render("设定人数:", True, (0, 0, 0))
        # 输入框
        self.input_box = InputBox(x_base, 180, w_btn, 32, self.font, '50')

        # 按钮
        self.btn_start = Button(x_base, 250, w_btn, 40, "开始/暂停", self.font, self.toggle_run)
        self.btn_reset = Button(x_base, 310, w_btn, 40, "重置/应用人数", self.font, self.reset_env)
        self.btn_traj = Button(x_base, 370, w_btn, 40, "显示轨迹: 开", self.font, self.toggle_traj)

        self.buttons = [self.btn_start, self.btn_reset, self.btn_traj]

    def reset_env(self):
        # 读取输入框的人数
        n_agents = self.input_box.get_value()

        # 重置状态
        self.is_running = False
        self.finished_once = False
        self.time_elapsed = 0.0
        self.record_time = []
        self.record_evacuated = []
        self.agents = []
        self.obstacles = []

        # 重建场景
        self._build_walls()
        self.spawn_agents(n_agents)
        self.total_agents = len(self.agents)
        self.remaining_agents = self.total_agents

    def _build_walls(self):
        ppm = Config.PIXELS_PER_METER
        w, h = Config.SIM_WIDTH, Config.SCREEN_HEIGHT

        # 房间边界
        self.obstacles.append(Obstacle(0, -10, w, 10))
        self.obstacles.append(Obstacle(0, h, w, 10))
        self.obstacles.append(Obstacle(-10, 0, 10, h))

        # 右侧带出口墙
        exit_h = 2.5 * ppm
        self.obstacles.append(Obstacle(w - 10, 0, 10, h / 2 - exit_h / 2))
        self.obstacles.append(Obstacle(w - 10, h / 2 + exit_h / 2, 10, h - (h / 2 + exit_h / 2)))

        # 中间障碍物
        obs_w, obs_h = 3 * ppm, 6 * ppm
        centers = [(w * 0.35, h * 0.25), (w * 0.65, h * 0.25), (w * 0.35, h * 0.75), (w * 0.65, h * 0.75)]
        for cx, cy in centers:
            self.obstacles.append(Obstacle(cx - obs_w / 2, cy - obs_h / 2, obs_w, obs_h))

        self.target = np.array([(w + 50) / ppm, h / 2 / ppm])

    def spawn_agents(self, count):
        ppm = Config.PIXELS_PER_METER
        for i in range(count):
            for _ in range(100):  # 尝试100次
                rx = random.uniform(20, Config.SIM_WIDTH * 0.8)
                ry = random.uniform(20, Config.SCREEN_HEIGHT - 20)
                pos = np.array([rx / ppm, ry / ppm])

                valid = True
                for obs in self.obstacles:
                    if np.linalg.norm(pos - obs.closest_point(pos)) < 0.5: valid = False; break
                for ag in self.agents:
                    if np.linalg.norm(pos - ag.pos) < 0.7: valid = False; break

                if valid:
                    self.agents.append(Agent(pos, i))
                    break

    def toggle_run(self):
        if self.remaining_agents > 0:
            self.is_running = not self.is_running

    def toggle_traj(self):
        self.show_traj = not self.show_traj
        self.btn_traj.text = f"显示轨迹: {'开' if self.show_traj else '关'}"

    def show_statistics(self):
        """弹出Matplotlib图表"""
        if not self.record_time: return

        # 设置字体支持中文
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
        fig.suptitle(f'疏散分析报告 (人数: {self.total_agents}, 耗时: {self.time_elapsed:.2f}s)')

        # 图1: 已疏散人数 vs 时间
        ax1.plot(self.record_time, self.record_evacuated, 'b-', linewidth=2)
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('累积疏散人数')
        ax1.set_title('疏散进度曲线')
        ax1.grid(True)

        # 图2: 疏散速率 (每秒疏散多少人) - 简单差分
        # 将数据按秒聚合计算流率
        max_time = int(self.time_elapsed) + 1
        flow_rates = np.zeros(max_time)
        for t, n in zip(self.record_time, self.record_evacuated):
            idx = int(t)
            if idx < max_time:
                flow_rates[idx] = max(flow_rates[idx], n)  # 取该秒最大的疏散数

        # 计算每秒增量
        per_second_flow = np.diff(flow_rates, prepend=0)

        ax2.bar(range(max_time), per_second_flow, color='orange', alpha=0.7)
        ax2.set_xlabel('时间 (s)')
        ax2.set_ylabel('流率 (人/s)')
        ax2.set_title('疏散流率 (Flow Rate)')
        ax2.grid(True, axis='y')

        plt.tight_layout()
        plt.show()

    def update(self):
        if not self.is_running: return

        dt = 1.0 / Config.FPS
        self.time_elapsed += dt

        active_count = 0
        for agent in self.agents:
            if not agent.finished:
                agent.update(dt, self.target, self.obstacles, self.agents)
                if agent.pos[0] * Config.PIXELS_PER_METER > Config.SIM_WIDTH:
                    agent.finished = True
                else:
                    active_count += 1

        self.remaining_agents = active_count

        # 记录数据 (每0.1秒记录一次，避免数据过多)
        if int(self.time_elapsed * 10) % 5 == 0:
            self.record_time.append(self.time_elapsed)
            self.record_evacuated.append(self.total_agents - self.remaining_agents)

        # 检查是否全部疏散完成
        if self.remaining_agents == 0 and not self.finished_once:
            self.is_running = False
            self.finished_once = True
            print(f"疏散完成! 总耗时: {self.time_elapsed:.2f}s")
            self.show_statistics()  # 弹出图表

    def draw(self):
        self.screen.fill(Config.COLOR_PANEL)

        # 1. 仿真区
        sim_surf = pygame.Surface((Config.SIM_WIDTH, Config.SCREEN_HEIGHT))
        sim_surf.fill(Config.COLOR_BG)
        ppm = Config.PIXELS_PER_METER

        if self.show_traj:
            for ag in self.agents:
                if len(ag.history) > 1:
                    pts = [(p[0] * ppm, p[1] * ppm) for p in ag.history]
                    pygame.draw.lines(sim_surf, ag.color, False, pts, 1)

        for obs in self.obstacles:
            color = (50, 50, 50) if obs.w_m < 2 else (180, 180, 180)
            pygame.draw.rect(sim_surf, color, obs.rect)

        for ag in self.agents:
            if ag.finished: continue
            pos = (int(ag.pos[0] * ppm), int(ag.pos[1] * ppm))
            pygame.draw.circle(sim_surf, ag.color, pos, int(ag.radius * ppm))
            pygame.draw.circle(sim_surf, (0, 0, 0), pos, int(ag.radius * ppm), 1)

        self.screen.blit(sim_surf, (0, 0))

        # 2. UI区
        ui_x = Config.SIM_WIDTH + 15

        # 文本信息
        info_lines = [
            f"时间: {self.time_elapsed:.1f} s",
            f"总人数: {self.total_agents}",
            f"剩余: {self.remaining_agents}",
            f"状态: {'进行中' if self.is_running else '停止'}"
        ]
        for i, line in enumerate(info_lines):
            txt = self.font.render(line, True, Config.COLOR_TEXT)
            self.screen.blit(txt, (ui_x, 30 + i * 30))

        # 输入框部分
        self.screen.blit(self.lbl_input, (ui_x, 155))
        self.input_box.draw(self.screen)

        # 按钮
        for btn in self.buttons:
            btn.draw(self.screen)

        pygame.display.flip()

    def run(self):
        while True:
            events = pygame.event.get()
            for event in events:
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
                self.input_box.handle_event(event)
                for btn in self.buttons:
                    btn.handle_event(event)

            self.update()
            self.draw()
            self.clock.tick(Config.FPS)


if __name__ == "__main__":
    app = SimulationApp()
    app.run()