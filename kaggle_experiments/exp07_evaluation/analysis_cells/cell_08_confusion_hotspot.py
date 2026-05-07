## CELL 08 — Confusion Hotspot: Pasangan True→Pred Paling Sering Salah

def top_confusion_pairs(true_col, pred_col, n=15):
    errors = df[df[true_col] != df[pred_col]].copy()
    pairs  = errors.groupby([true_col, pred_col]).size().reset_index(name='count')
    pairs  = pairs.sort_values('count', ascending=False).head(n)
    pairs['true_desc'] = pairs[true_col].map(lv5_to_desc).str[:50]
    pairs['pred_desc'] = pairs[pred_col].map(lv5_to_desc).str[:50]
    return pairs

print("=" * 80)
print("TOP 15 CONFUSION PAIRS — IndoBERT (EXP-03)")
print("=" * 80)
pairs_ib = top_confusion_pairs('true_lv5', 'pred_indobert')
print(pairs_ib[['true_lv5','pred_indobert','count','true_desc','pred_desc']].to_string(index=False))

print("\n" + "=" * 80)
print("TOP 15 CONFUSION PAIRS — Co-Teaching (EXP-04)")
print("=" * 80)
pairs_ct = top_confusion_pairs('true_lv5', 'pred_coteaching')
print(pairs_ct[['true_lv5','pred_coteaching','count','true_desc','pred_desc']].to_string(index=False))

# ── Heatmap: Top 20 kelas paling sering salah ──────────────────────────
top_error_classes = (
    df[~df['indobert_correct']]['true_lv5']
    .value_counts()
    .head(20)
    .index.tolist()
)

for model_key, model_name in [('pred_indobert', 'IndoBERT'), ('pred_coteaching', 'Co-Teaching')]:
    mask   = df['true_lv5'].isin(top_error_classes)
    sub    = df[mask]
    labels = top_error_classes

    cm = confusion_matrix(sub['true_lv5'], sub[model_key], labels=labels)
    np.fill_diagonal(cm, 0)   # Remove diagonal (correct predictions)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, xticklabels=labels, yticklabels=labels,
                cmap='Reds', linewidths=0.3, annot=False, ax=ax)
    ax.set_title(f'Confusion Heatmap (Top-20 Error Classes) — {model_name}\n'
                 'Diagonal dihapus; warna = frekuensi salah prediksi', fontsize=12)
    ax.set_xlabel(f'Predicted ({model_name})', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)
    ax.tick_params(axis='x', rotation=45, labelsize=7)
    ax.tick_params(axis='y', rotation=0, labelsize=7)
    plt.tight_layout()
    plt.show()

# ── Pairs yang BERKURANG di Co-Teaching (CT memperbaiki) ──────────────
merged = pairs_ib.merge(
    pairs_ct.rename(columns={'pred_coteaching':'pred_indobert','count':'count_ct'}),
    on=['true_lv5','pred_indobert'], how='left'
)
merged['count_ct'] = merged['count_ct'].fillna(0).astype(int)
merged['delta'] = merged['count_ct'] - merged['count']
print("\nConfusion pairs yang BERKURANG di Co-Teaching (CT memperbaiki):")
print(merged[merged['delta'] < 0].sort_values('delta')[['true_lv5','pred_indobert','count','count_ct','delta','true_desc']].to_string(index=False))
