"""Two headline figures for the README:
1) baseline vs final AUC by skin tone (the gap, and its closing)
2) the dark-skin AUC journey across every mitigation attempt."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NAVY, TEAL, CORAL, GREY = '#1f3a5f', '#2a9d8f', '#e76f51', '#8d99ae'

# ---------- Figure 1: baseline vs final by tone ----------
tones = ['Light', 'Medium', 'Dark']
baseline = [0.642, 0.725, 0.498]
final = [0.677, 0.741, 0.705]
x = np.arange(len(tones))
w = 0.36

fig, ax = plt.subplots(figsize=(8, 5))
b1 = ax.bar(x - w/2, baseline, w, label='Baseline model', color=GREY)
b2 = ax.bar(x + w/2, final, w, label='After full mitigation', color=TEAL)
ax.axhline(0.5, ls='--', lw=1, color=CORAL)
ax.text(2.35, 0.512, 'random (0.50)', color=CORAL, fontsize=9, ha='right')
ax.set_ylabel('ROC-AUC on DDI (held-out test)', fontsize=11)
ax.set_title('Closing the skin-tone fairness gap', fontsize=13, weight='bold')
ax.set_xticks(x); ax.set_xticklabels(tones, fontsize=11)
ax.set_ylim(0.4, 0.85)
ax.legend(frameon=False, fontsize=10, loc='upper left')
for bars in (b1, b2):
    for bar in bars:
        ax.annotate(f'{bar.get_height():.3f}', (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontsize=9)
ax.annotate('', xy=(2 + w/2, 0.705), xytext=(2 - w/2, 0.498),
            arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.6))
ax.text(2.02, 0.60, '+0.21', color=NAVY, fontsize=11, weight='bold')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig('figures/results_by_tone.png', dpi=130, bbox_inches='tight')
print("saved figures/results_by_tone.png")

# ---------- Figure 2: dark-skin AUC journey ----------
steps = ['Baseline', 'Diverse\nfine-tuning', 'Colour\nconstancy',
         'Clinical data\n+ oversample', 'Tuned\noversample', 'Full data\nintegration']
dark = [0.498, 0.512, 0.508, 0.619, 0.665, 0.705]
colors = [GREY, GREY, GREY, TEAL, TEAL, NAVY]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(range(len(steps)), dark, color=colors)
ax.axhline(0.5, ls='--', lw=1, color=CORAL)
ax.text(5.4, 0.508, 'random', color=CORAL, fontsize=9, ha='right')
ax.set_ylabel('Dark-skin ROC-AUC on DDI', fontsize=11)
ax.set_title('What it took to fix dark-skin performance', fontsize=13, weight='bold')
ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps, fontsize=9)
ax.set_ylim(0.45, 0.78)
for bar, v in zip(bars, dark):
    ax.annotate(f'{v:.3f}', (bar.get_x() + bar.get_width()/2, v), ha='center', va='bottom', fontsize=9)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
plt.tight_layout()
plt.savefig('figures/dark_skin_journey.png', dpi=130, bbox_inches='tight')
print("saved figures/dark_skin_journey.png")
