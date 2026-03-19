import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
import datetime
from collections import deque
from pathlib import Path
from common.utils import load_model, get_initial_state, add_state, recent_state, del_record
from model import DQN
from env import PanicEnv, width, height

def test(env, args): 
    # 创建时间戳文件夹
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = f'screenshots/statistics/{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    
    current_model = DQN(env, args).to(args.device)
    current_model.eval()

    load_model(current_model, args)

    episode_reward = 0
    episode_length = 0
    
    # 统计数据
    remaining_data = []  # 每5步记录剩余人数
    total_agents = env.num_agents
    evacuated_count = 0  # 疏散的总人数

    state_buffer = deque(maxlen=args.action_repeat)
    states_deque = actions_deque = rewards_deque = None
    state, state_buffer = get_initial_state(env, state_buffer, args.action_repeat)
    
    frame_idx = 0
    while True:
        action = current_model.act(torch.FloatTensor(state).to(args.device), 0.)
        next_state, reward, done, end = env.step(action, save_screenshots=True)
        add_state(next_state, state_buffer)
        next_state = recent_state(state_buffer)

        state = next_state
        episode_reward += np.array(reward).mean()
        episode_length += 1
        
        # 统计本帧到达出口的智能体
        frame_evacuated = 0
        
        r_index = 0
        for r in range(len(done)):
            if done[r] is True:
                frame_evacuated += 1
                state_buffer, states_deque, actions_deque, rewards_deque = \
                    del_record(r_index, state_buffer, states_deque, actions_deque, rewards_deque)
                r_index -= 1
            r_index += 1
        
        evacuated_count += frame_evacuated
        
        # 每5步记录一次剩余人数
        if frame_idx % 5 == 0:
            remaining_data.append({
                'step': frame_idx,
                'remaining': total_agents - evacuated_count
            })
        
        frame_idx += 1
        next_state = recent_state(state_buffer)
        state = next_state

        if end:
            # 确保最后一帧也被记录
            if frame_idx % 5 != 0:
                remaining_data.append({
                    'step': frame_idx,
                    'remaining': total_agents - evacuated_count
                })
            break
    
    PanicEnv.display(True)
    print("\nTest Result - Reward {:.2f} Length {}".format(episode_reward, episode_length))
    print("Total Evacuated: {} agents".format(evacuated_count))
    
    # 保存剩余人数数据到CSV文件
    save_remaining_data(remaining_data, output_dir)
    
    # 生成热力图
    generate_heatmap(output_dir)
    
    print(f"\nAll results saved to: {output_dir}")


def save_remaining_data(remaining_data, output_dir):
    """保存剩余人数数据到CSV文件"""
    import pandas as pd
    
    df = pd.DataFrame(remaining_data)
    csv_path = os.path.join(output_dir, 'remaining_data.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nRemaining data saved to: {csv_path}")
    print(f"Total records: {len(remaining_data)}")

def generate_heatmap(output_dir):
    """生成疏散轨迹热力图"""
    
    # 读取背景图
    bg_path = 'screenshots/background_white.png'
    if not os.path.exists(bg_path):
        print(f"Warning: Background not found at {bg_path}")
        return
    
    bg_raw = cv2.imread(bg_path)
    if bg_raw is None:
        print("Warning: Failed to load background image")
        return
    
    # 确保尺寸正确
    if bg_raw.shape[:2] != (height, width):
        bg_raw = cv2.resize(bg_raw, (width, height))
    
    bg_display = bg_raw.copy()
    
    # 处理视频帧累积轨迹
    accumulator = np.zeros((height, width), dtype=np.float32)
    video_dir = 'screenshots/videos'
    
    if not os.path.exists(video_dir):
        print(f"Warning: Video directory not found at {video_dir}")
        return
    
    video_files = [f for f in os.listdir(video_dir) if f.endswith('.mp4')]
    if not video_files:
        print("Warning: No video files found")
        return
    
    # 使用最新的视频
    latest_video = max([os.path.join(video_dir, f) for f in video_files], 
                      key=os.path.getmtime)
    
    cap = cv2.VideoCapture(latest_video)
    if not cap.isOpened():
        print("Warning: Failed to open video file")
        return
    
    print(f"Processing video: {latest_video}")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        
        diff = cv2.absdiff(frame, bg_raw)
        gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_diff, 20, 1, cv2.THRESH_BINARY)
        accumulator += mask
        
        frame_count += 1
    
    cap.release()
    
    # 生成热力图
    if np.max(accumulator) == 0:
        print("Warning: No trajectory detected")
        return
    
    print(f"Max accumulation value: {np.max(accumulator)}")
    
    heatmap_norm = np.log1p(accumulator)
    heatmap_norm = cv2.GaussianBlur(heatmap_norm, (21, 21), 0)
    heatmap_norm = cv2.normalize(heatmap_norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)
    
    final_img = bg_display.copy()
    heat_mask = heatmap_norm > 5
    
    alpha = 0.7
    final_img[heat_mask] = cv2.addWeighted(
        final_img[heat_mask], 1-alpha, 
        heatmap_color[heat_mask], alpha, 0
    )
    
    # 重绘墙壁
    gray_display = cv2.cvtColor(bg_display, cv2.COLOR_BGR2GRAY)
    walls = gray_display < 128
    final_img[walls] = (0, 0, 0)
    
    # 保存热力图
    heatmap_path = os.path.join(output_dir, 'trajectory_heatmap.png')
    cv2.imwrite(heatmap_path, final_img)
    print(f"Heatmap saved to: {heatmap_path}")
    