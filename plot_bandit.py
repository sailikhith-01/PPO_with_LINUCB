import os
import pandas as pd
import matplotlib.pyplot as plt

csv_path = os.path.expanduser('~/ros2_ws/archive_good_run/bandit_data.csv')
out_path = os.path.expanduser('~/ros2_ws/archive_good_run/baseline_plots.png')

df = pd.read_csv(csv_path)
df['rolling_50'] = df['reward'].rolling(50).mean()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 1. Rolling 50-step reward mean
axes[0].plot(df['step'], df['rolling_50'], color='tab:blue', linewidth=1.8)
axes[0].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[0].set_title('Rolling 50-Step Mean Reward')
axes[0].set_xlabel('Step')
axes[0].set_ylabel('Mean Reward')
axes[0].grid(True, alpha=0.3)

# 2. Cumulative reward curve
axes[1].plot(df['step'], df['cumulative_reward'], color='tab:green', linewidth=1.8)
axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[1].set_title('Cumulative Reward')
axes[1].set_xlabel('Step')
axes[1].set_ylabel('Total Reward')
axes[1].grid(True, alpha=0.3)

# 3. Action distribution bar chart
action_labels = {
    0: '0: Fast Fwd',
    1: '1: Slow Fwd',
    2: '2: Left',
    3: '3: Right',
    4: '4: Escape'
}
counts = df['action'].value_counts().sort_index()
labels = [action_labels.get(i, str(i)) for i in counts.index]
axes[2].bar(labels, counts.values, color='tab:orange')
axes[2].set_title('Action Distribution')
axes[2].set_xlabel('Action')
axes[2].set_ylabel('Count')
axes[2].tick_params(axis='x', rotation=20)
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f'Saved plot to: {out_path}')
plt.show()
