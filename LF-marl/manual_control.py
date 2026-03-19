"""
手动控制智能体的游戏Demo
键盘映射:
    W - 向上 (Forward)
    S - 向下 (Backward)
    A - 向左 (Left)
    D - 向右 (Right)
    Q - 左上 (FL)
    E - 右上 (FR)
    Z - 左下 (BL)
    C - 右下 (BR)
    ESC/P - 退出
"""
import cv2
import random
from env import PanicEnv, Direction

def main():
    # 初始化环境（可配置智能体数量)
    num_agents = 40  # 修改这里可以调整智能体总数
    print("="*60)
    print(f"手动控制游戏启动 (总智能体数: {num_agents})")
    print("="*60)
    env = PanicEnv(num_agents=num_agents, load_agents=True, read_agents=True, render=True)
    
    # 重置环境
    state = env.reset(save_screenshots=False)
    
    # 随机选择一个Leader作为手动控制对象
    leader_indices = env.get_leader_indices()
    if not leader_indices:
        print("错误：没有找到Leader智能体！")
        return
    
    controlled_agent_idx = random.choice(leader_indices)
    print(f"随机选择 Agent {controlled_agent_idx} (Leader) 作为手动控制对象")
    print(f"总共有 {len(leader_indices)} 个Leaders, {env.num_agents - len(leader_indices)} 个Followers")
    
    # 获取智能体初始信息
    agent = env.agents_[controlled_agent_idx]
    print(f"受控智能体初始位置: ({agent.position_.x:.2f}, {agent.position_.y:.2f})")
    print(f"智能体半径: {agent.radius_:.2f}m")
    print(f"智能体最大速度: {agent.max_speed_:.2f}m/s")
    print("\n键盘控制说明:")
    print("  W-上  S-下  A-左  D-右")
    print("  Q-左上  E-右上  Z-左下  C-右下")
    print("  ESC/P-退出")
    print("="*60)
    
    # 创建窗口
    window_name = 'Manual Control (Multi-Agent)'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1000, 400)
    
    # 键盘到动作的映射
    key_to_action = {
        ord('w'): Direction.Forward.value,
        ord('W'): Direction.Forward.value,
        ord('s'): Direction.Backward.value,
        ord('S'): Direction.Backward.value,
        ord('a'): Direction.Left.value,
        ord('A'): Direction.Left.value,
        ord('d'): Direction.Right.value,
        ord('D'): Direction.Right.value,
        ord('q'): Direction.FL.value,
        ord('Q'): Direction.FL.value,
        ord('e'): Direction.FR.value,
        ord('E'): Direction.FR.value,
        ord('z'): Direction.BL.value,
        ord('Z'): Direction.BL.value,
        ord('c'): Direction.BR.value,
        ord('C'): Direction.BR.value,
    }
    
    action_names = {
        Direction.Forward.value: "向上 ↑",
        Direction.Backward.value: "向下 ↓",
        Direction.Left.value: "向左 ←",
        Direction.Right.value: "向右 →",
        Direction.FL.value: "左上 ↖",
        Direction.FR.value: "右上 ↗",
        Direction.BL.value: "左下 ↙",
        Direction.BR.value: "右下 ↘",
    }
    
    # 所有可能的动作
    all_actions = list(Direction)
    
    step = 0
    done = False
    
    # 初始渲染函数
    def render_frame():
        """渲染当前帧"""
        img = cv2.imread('screenshots/background.png')
        if img is None:
            env._redraw_background()
            img = cv2.imread('screenshots/background.png')
        
        # 绘制所有智能体
        active_count = 0
        for i, agent in enumerate(env.agents_):
            if not env.arrived[i]:
                active_count += 1
                pos = agent.position_
                vel = agent.velocity_
                
                # 使用智能体原始颜色 (RGB -> BGR转换)
                agent_color = agent.color_
                color = (int(agent_color[2]), int(agent_color[1]), int(agent_color[0]))
                
                # 绘制智能体
                pos_screen = env.view.map_to_screen(pos)
                radius_screen = max(int(agent.radius_ * env.view.scale_x), 5)
                cv2.circle(img, pos_screen, radius_screen, color, -1)
                
                # 为手动控制的智能体添加白色边框标记
                if i == controlled_agent_idx:
                    cv2.circle(img, pos_screen, radius_screen + 3, (255, 255, 255), 2)
                
                # 绘制速度向量（仅手动控制的智能体）
                if i == controlled_agent_idx and abs(vel) > 0.1:
                    vel_scale = 30
                    end_x = int(pos_screen[0] + vel.x * vel_scale)
                    end_y = int(pos_screen[1] - vel.y * vel_scale)
                    cv2.arrowedLine(img, pos_screen, (end_x, end_y), (0, 255, 255), 2, tipLength=0.3)
        
        # 显示受控智能体信息
        if controlled_agent_idx < len(env.agents_) and not env.arrived[controlled_agent_idx]:
            agent = env.agents_[controlled_agent_idx]
            pos = agent.position_
            vel = agent.velocity_
            speed = abs(vel)
            dfs = env.get_geo_distance(pos)
            
            info_lines = [
                f"Step: {step}",
                f"Active Agents: {active_count}/{num_agents}",
                f"[Agent {controlled_agent_idx} - Leader - Manual Control]",
                f"Position: ({pos.x:.2f}, {pos.y:.2f})",
                f"Velocity: ({vel.x:.2f}, {vel.y:.2f})",
                f"Speed: {speed:.2f} m/s",
                f"DFS: {dfs:.2f} m",
                f"[Waiting for input...]",
            ]
            
            y_offset = 30
            for line in info_lines:
                cv2.putText(img, line, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.6, (255, 255, 255), 2)
                y_offset += 30
            
            cv2.putText(img, "Press WASD/QEZC to move | ESC-Quit", 
                       (10, 370), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        else:
            # 受控智能体已到达
            cv2.putText(img, f"AGENT {controlled_agent_idx} REACHED!", (320, 180), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
            cv2.putText(img, f"Total Steps: {step}", (430, 230), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(img, f"Active: {active_count}/{num_agents}", (420, 270), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.imshow(window_name, img)
        return img

    # 显示初始状态
    render_frame()
    print("\n等待输入动作...")
    
    while not done:
        # 阻塞等待键盘输入
        key = cv2.waitKey(0) & 0xFF
        
        # 检查退出键
        if key == 27 or key == ord('p') or key == ord('P'):  # ESC or P
            print("\n游戏退出")
            break
        
        # 检查是否是有效动作键
        if key not in key_to_action:
            print(f"无效按键，请使用 WASD/QEZC 控制")
            continue
        
        # 获取手动控制的动作
        manual_action = key_to_action[key]
        
        # 为所有Leader生成动作列表（按索引顺序）
        actions = []
        current_leaders = env.get_leader_indices()
        for leader_idx in current_leaders:
            if leader_idx == controlled_agent_idx:
                # 受控Leader使用手动动作
                actions.append(manual_action)
            else:
                # 其他Leader使用随机动作
                random_action = random.choice(all_actions).value
                actions.append(random_action)
        
        # 执行一步
        next_state, rewards, dones, end = env.step(actions, save_screenshots=False)
        
        # 输出关键数据到终端（仅受控智能体)
        # 找到受控智能体在rewards中的索引
        current_leaders = env.get_leader_indices()
        if controlled_agent_idx in current_leaders:
            reward_idx = current_leaders.index(controlled_agent_idx)
            reward = rewards[reward_idx] if reward_idx < len(rewards) else 0.0
        else:
            reward = 0.0
        
        if controlled_agent_idx < len(env.agents_):
            agent = env.agents_[controlled_agent_idx]
            pos = agent.position_
            vel = agent.velocity_
            speed = abs(vel)
        else:
            pos = None
            vel = None
            speed = 0.0
        
        # 统计仍在移动的智能体数量
        active_agents = sum(1 for arrived in env.arrived if not arrived)
        
        if pos is not None:
            print(f"[Step {step:3d}] "
                  f"Action:{action_names.get(manual_action, 'None'):5s} | "
                  f"Pos:({pos.x:6.2f},{pos.y:6.2f}) | "
                  f"Vel:({vel.x:5.2f},{vel.y:5.2f}) | "
                  f"Speed:{speed:4.2f} | "
                  f"Reward:{reward:7.3f} | "
                  f"Active:{active_agents}/{num_agents}")
        else:
            print(f"[Step {step:3d}] Agent {controlled_agent_idx} is no longer available")
        
        step += 1
        done = end
        
        # 渲染更新后的状态
        final_img = render_frame()
        
        # 检查是否到达终点
        if controlled_agent_idx < len(env.arrived) and env.arrived[controlled_agent_idx]:
            print("\n" + "="*60)
            print(f"🎉 恭喜！受控智能体(Agent {controlled_agent_idx} - Leader)成功到达出口！")
            print(f"总步数: {step}")
            if pos is not None:
                print(f"最终位置: ({pos.x:.2f}, {pos.y:.2f})")
            active_agents = sum(1 for arrived in env.arrived if not arrived)
            print(f"剩余活跃智能体: {active_agents}/{num_agents}")
            print("="*60)
            print("按任意键退出...")
            cv2.waitKey(0)
            break
        
        # 超过最大步数
        if step >= 500:
            print("\n达到最大步数限制")
            break
        
        print("等待下一个输入...")
    
    cv2.destroyAllWindows()
    print("\n游戏结束")

if __name__ == "__main__":
    main()
