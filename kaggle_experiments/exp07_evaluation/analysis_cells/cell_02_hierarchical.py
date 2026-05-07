## CELL 02 — Hierarchical Metrics: Degradasi Akurasi per Level KBLI
## Menunjukkan seberapa jauh model "salah" secara hierarki

# ── Hitung akurasi di setiap level hierarki ────────────────────────────
# Naming convention dari cell_00:
#   lv5  → 'pred_tfidf', 'pred_indobert', 'pred_coteaching' / 'true_lv5'
#   lv1-4 → 'tfidf_lv1'...'tfidf_lv4' / 'true_lv1'...'true_lv4'
levels  = ['lv1', 'lv2', 'lv3', 'lv4', 'lv5']
results = {'Level': levels}

for model_key in ['tfidf', 'indobert', 'coteaching']:
    accs = []
    for lv in levels:
        true_col = f'true_{lv}'
        pred_col = f'pred_{model_key}' if lv == 'lv5' else f'{model_key}_{lv}'
        accs.append(accuracy_score(df[true_col], df[pred_col]))
    results[model_key] = accs

hier_df = pd.DataFrame(results).set_index('Level')

print("Hierarchical Accuracy per Level:")
print(hier_df.to_string())

# ── Line Chart ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))

styles = {
    'tfidf'      : ('TF-IDF LogReg',      '#aaaaaa', '--', 's'),
    'indobert'   : ('IndoBERT Baseline',   '#4e9af1', '-',  'o'),
    'coteaching' : ('Co-Teaching Han',     '#2a9d8f', '-',  '^'),
}

for key, (label, color, ls, marker) in styles.items():
    vals = hier_df[key].values
    ax.plot(levels, vals, label=label, color=color, linestyle=ls,
            marker=marker, markersize=8, linewidth=2)
    # Annotate last point
    ax.annotate(f'{vals[-1]:.3f}', xy=(4, vals[-1]),
                xytext=(4.05, vals[-1]), fontsize=9, color=color, va='center')

ax.set_xlabel('Level Hierarki KBLI', fontsize=11)
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_title('Degradasi Akurasi Hierarki KBLI: EXP-03 vs EXP-04\n'
             '(lv1=Seksi, lv2=Divisi, lv3=Golongan, lv4=Subgolongan, lv5=Kelompok)',
             fontsize=12)
ax.set_ylim(0.4, 1.0)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.4)

# Shade the "gap" between models at each level
for i, lv in enumerate(levels):
    y_ib = hier_df.loc[lv, 'indobert']
    y_ct = hier_df.loc[lv, 'coteaching']
    ax.fill_between([i-0.05, i+0.05], [y_ib, y_ib], [y_ct, y_ct],
                    color='green', alpha=0.2)

plt.tight_layout()
plt.show()

# ── Delta table ────────────────────────────────────────────────────────
delta_df = pd.DataFrame({
    'Δ CoTeaching - IndoBERT': hier_df['coteaching'] - hier_df['indobert'],
    'Δ CoTeaching - TF-IDF'  : hier_df['coteaching'] - hier_df['tfidf'],
})
print("\nDelta Improvement:")
print(delta_df.to_string())
