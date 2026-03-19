import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# 设置中文字体
# plt.rcParams['font.sans-serif'] = ['SimSun']  # 用于显示中文
plt.rcParams['axes.unicode_minus'] = False  # 用于正常显示负号

plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]  # 英文字体为新罗马，中文字体为宋体
plt.rcParams["font.serif"] = ["Times New Roman", "SimSun"]  # 衬线字体
plt.rcParams["font.sans-serif"] = ["Times New Roman", "SimSun", "Arial", "SimHei"]  # 无衬线字体，与Latex相关
plt.rcParams["mathtext.fontset"] = "custom" # 设置LaTeX字体为用户自定义，这里演示，就不用computer modern了

def softmax(x, temperature=1.0):
    """计算 softmax 函数，支持温度参数"""
    x = np.array(x, dtype=float)
    e_x = np.exp((x - np.max(x)) / temperature)
    return e_x / np.sum(e_x)

def relu(x):
    return np.maximum(0, x)

# ── 图1：不同输入的 softmax 输出示例 ─────────────────────────────────────────
logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
labels = [f'$z_{i+1}$={v:.0f}' for i, v in enumerate(logits)]
probs  = softmax(logits)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

x = np.linspace(-10, 10, 100)
y = relu(x)

# 绘制 ReLU 函数图像
ax1.plot(x, y, linewidth=2, label='ReLU')
ax1.tick_params(axis='both', which='major', labelsize=16)
ax1.set_title('ReLU', fontsize=18)
ax1.grid(axis='y', linestyle='--', alpha=0.5)

# 柱状图展示 logits → softmax 输出
x = np.arange(len(logits))
bars = ax2.bar(x, probs, color=plt.cm.Blues(np.linspace(0.4, 0.9, len(logits))),
              edgecolor='white', linewidth=1.2, zorder=3)
for bar, p in zip(bars, probs):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
            f'{p:.3f}', ha='center', va='bottom', fontsize=16)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=16)
ax2.tick_params(axis='both', which='major', labelsize=16)
ax2.set_title('Softmax', fontsize=18)
ax2.set_ylim(0, max(probs) * 1.18)
ax2.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)

plt.tight_layout()
plt.savefig('激活函数.pdf', format='pdf', bbox_inches='tight')
plt.show()
