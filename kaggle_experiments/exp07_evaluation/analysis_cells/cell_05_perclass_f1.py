## CELL 05 — Per-Class F1: Pemenang dan Pecundang Co-Teaching vs IndoBERT

from sklearn.metrics import f1_score

# ── Per-class F1 untuk setiap model ───────────────────────────────────
classes = sorted(df['true_lv5'].unique())

f1_ib  = f1_score(df['true_lv5'], df['pred_indobert'],   average=None, labels=classes, zero_division=0)
f1_ct  = f1_score(df['true_lv5'], df['pred_coteaching'], average=None, labels=classes, zero_division=0)
f1_tf  = f1_score(df['true_lv5'], df['pred_tfidf'],      average=None, labels=classes, zero_division=0)

per_class = pd.DataFrame({
    'class'         : classes,
    'f1_tfidf'      : f1_tf,
    'f1_indobert'   : f1_ib,
    'f1_coteaching' : f1_ct,
    'support'       : [(df['true_lv5'] == c).sum() for c in classes],
})
per_class['delta_ct_ib'] = per_class['f1_coteaching'] - per_class['f1_indobert']
per_class['desc'] = per_class['class'].map(lv5_to_desc)

# ── Top winners: Co-Teaching jauh lebih baik ──────────────────────────
winners = per_class.nlargest(15, 'delta_ct_ib')[['class','desc','f1_indobert','f1_coteaching','delta_ct_ib','support']]
print("TOP 15 CLASSES — Co-Teaching JAUH LEBIH BAIK dari IndoBERT:")
print(winners.to_string(index=False))

# ── Top losers: Co-Teaching lebih buruk ───────────────────────────────
losers = per_class.nsmallest(15, 'delta_ct_ib')[['class','desc','f1_indobert','f1_coteaching','delta_ct_ib','support']]
print("\nTOP 15 CLASSES — Co-Teaching LEBIH BURUK dari IndoBERT:")
print(losers.to_string(index=False))

# ── Scatter plot: delta vs support ───────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
sc = ax.scatter(per_class['support'], per_class['delta_ct_ib'],
                c=per_class['delta_ct_ib'], cmap='RdYlGn',
                alpha=0.6, s=60, edgecolors='gray', linewidth=0.3)
ax.axhline(0, color='black', linewidth=1.5, linestyle='--')
plt.colorbar(sc, ax=ax, label='Δ F1 (Co-Teaching - IndoBERT)')
ax.set_xlabel('Support (jumlah sampel per kelas)', fontsize=11)
ax.set_ylabel('Δ F1 Score (Co-Teaching - IndoBERT)', fontsize=11)
ax.set_title('Per-Class F1 Delta: Co-Teaching vs IndoBERT\n'
             'Hijau = CT menang, Merah = CT kalah', fontsize=12)

# Annotate outliers
for _, row in per_class.nlargest(5, 'delta_ct_ib').iterrows():
    ax.annotate(row['class'], (row['support'], row['delta_ct_ib']),
                fontsize=7, color='darkgreen', ha='left')
for _, row in per_class.nsmallest(5, 'delta_ct_ib').iterrows():
    ax.annotate(row['class'], (row['support'], row['delta_ct_ib']),
                fontsize=7, color='darkred', ha='left')

plt.tight_layout()
plt.show()

print(f"\nKelas dimana CT lebih baik : {(per_class['delta_ct_ib'] > 0).sum()} / {len(per_class)}")
print(f"Kelas dimana CT lebih buruk: {(per_class['delta_ct_ib'] < 0).sum()} / {len(per_class)}")
print(f"Kelas sama saja            : {(per_class['delta_ct_ib'] == 0).sum()} / {len(per_class)}")
