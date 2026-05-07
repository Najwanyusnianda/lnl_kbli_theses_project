## CELL 01 — Scorecard: Overall Metrics Comparison (Extended)
## Menampilkan semua metrik kunci dalam satu tabel + bar chart

# ── Hitung semua metrik ────────────────────────────────────────────────
models = {
    'TF-IDF LogReg'          : 'tfidf',
    'IndoBERT Baseline'      : 'indobert',
    'Co-Teaching Han (EXP-04)': 'coteaching',
}

rows = []
for name, key in models.items():
    pred_col = f'pred_{key}'
    acc  = accuracy_score(df['true_lv5'], df[pred_col])
    f1   = f1_score(df['true_lv5'], df[pred_col], average='macro', zero_division=0)
    wf1  = f1_score(df['true_lv5'], df[pred_col], average='weighted', zero_division=0)
    rows.append({'Model': name, 'Accuracy': acc, 'Macro F1': f1, 'Weighted F1': wf1})

scorecard = pd.DataFrame(rows).set_index('Model')

# Tambah delta vs baseline IndoBERT
baseline_vals = scorecard.loc['IndoBERT Baseline']
scorecard['Δ Acc vs Baseline']  = scorecard['Accuracy']  - baseline_vals['Accuracy']
scorecard['Δ Macro F1 vs Baseline'] = scorecard['Macro F1'] - baseline_vals['Macro F1']

print("=" * 70)
print("OVERALL METRICS SCORECARD")
print("=" * 70)
print(scorecard.to_string())

# ── Bar Chart ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
metrics  = ['Accuracy', 'Macro F1', 'Weighted F1']
colors   = ['#4e9af1', '#f4a261', '#2a9d8f']
labels   = list(models.keys())
x        = np.arange(len(labels))

for ax, metric, color in zip(axes, metrics, colors):
    vals = [scorecard.loc[l, metric] for l in labels]
    bars = ax.bar(x, vals, color=color, alpha=0.85, edgecolor='white', linewidth=1.2)
    ax.set_title(metric, fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['TF-IDF', 'IndoBERT', 'Co-Teaching'], fontsize=10)
    ax.set_ylim(0.45, 0.70)
    ax.set_ylabel('Score')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

fig.suptitle('Perbandingan Metrik Keseluruhan: EXP-03 vs EXP-04', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()
