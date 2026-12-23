import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

default_csv = os.path.expanduser('~/ros2_ws/logs/bandit_data.csv')
csv_path = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else default_csv
out_path = os.path.join(os.path.dirname(csv_path), 'bandit_plots.png')

df = pd.read_csv(csv_path)
df['rolling_50'] = df['reward'].rolling(50).mean()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

axes[0].plot(df['step'], df['rolling_50'], linewidth=1.8)
axes[0].axhline(0, linestyle='--', linewidth=1)
axes[0].set_title('Rolling 50-Step Mean Reward')
axes[0].set_xlabel('Step')
axes[0].set_ylabel('Mean Reward')
axes[0].grid(True, alpha=0.3)

axes[1].plot(df['step'], df['cumulative_reward'], linewidth=1.8)
axes[1].axhline(0, linestyle='--', linewidth=1)
axes[1].set_title('Cumulative Reward')
axes[1].set_xlabel('Step')
axes[1].set_ylabel('Cumulative Reward')
axes[1].grid(True, alpha=0.3)

labels_map = {
    0: '0: Fast Fwd',
    1: '1: Slow Fwd',
    2: '2: Left',
    3: '3: Right',
    4: '4: Escape',
}
counts = df['action'].value_counts().sort_index()
axes[2].bar([labels_map.get(int(i), str(i)) for i in counts.index], counts.values)
axes[2].set_title('Action Distribution')
axes[2].set_xlabel('Action')
axes[2].set_ylabel('Count')
axes[2].tick_params(axis='x', rotation=20)
axes[2].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f'Saved graph to: {out_path}')
