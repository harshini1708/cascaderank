import os
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("docs/assets", exist_ok=True)

# 1. Pipeline Funnel Chart (Performance/Latency)
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

stages = ['1. Retrieval (FAISS)', '2. LambdaRank', '3. Cross-Encoder', '4. Diversity (MMR)']
candidates = [500, 50, 20, 10]
latency = [5, 15, 150, 5]

x = np.arange(len(stages))
width = 0.35

ax1 = ax
ax2 = ax1.twinx()

bars = ax1.bar(x - width/2, candidates, width, label='Candidates Remaining', color='#4C78A8')
line = ax2.plot(x + width/2, latency, color='#F58518', marker='o', linewidth=3, markersize=10, label='Stage Latency (ms)')

ax1.set_ylabel('Number of Candidates', fontsize=12, color='#4C78A8')
ax2.set_ylabel('Latency (ms)', fontsize=12, color='#F58518')
ax1.set_title('Recommendation Funnel: Candidates vs. Latency Budget', fontsize=16, pad=20)
ax1.set_xticks(x)
ax1.set_xticklabels(stages, fontsize=11)

# Add values on bars
for bar in bars:
    height = bar.get_height()
    ax1.annotate(f'{height}',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  
                textcoords="offset points",
                ha='center', va='bottom', color='white', fontweight='bold')

for i, txt in enumerate(latency):
    ax2.annotate(f'{txt}ms', (x[i] + width/2, latency[i]), xytext=(0, 10), textcoords='offset points', ha='center', color='#F58518', fontweight='bold')

plt.tight_layout()
plt.savefig('docs/assets/funnel_chart.png', transparent=False, facecolor='#1a1a1a')
plt.close()

# 2. Ablation Study Chart
fig, ax = plt.subplots(figsize=(10, 5), dpi=300)

components = ['Popularity Signal', 'Embedding Similarity', 'Bayesian Cold-Start', 'Freshness Decay', 'Category Matching']
impact = [0.0914, 0.0267, 0.0234, 0.0118, 0.0064]

y_pos = np.arange(len(components))
bars = ax.barh(y_pos, impact, align='center', color=['#54A24B', '#4C78A8', '#E45756', '#F58518', '#B279A2'])
ax.set_yticks(y_pos)
ax.set_yticklabels(components, fontsize=12)
ax.invert_yaxis()  
ax.set_xlabel('Absolute Drop in nDCG@10 if Removed', fontsize=12)
ax.set_title('Ablation Study: Component Importance', fontsize=16, pad=20)

for bar in bars:
    width = bar.get_width()
    ax.annotate(f'+{width:.4f}',
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(5, 0),
                textcoords="offset points",
                ha='left', va='center', color='white', fontweight='bold')

plt.tight_layout()
plt.savefig('docs/assets/ablation_chart.png', transparent=False, facecolor='#1a1a1a')
plt.close()
