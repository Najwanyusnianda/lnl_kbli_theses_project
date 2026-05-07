## CELL 09 — Analisis "Hard Samples": Kasus Semua Model Salah
## Siapa sampel paling susah? Apakah ini noise atau kasus ambigu?

all_wrong = df[~df['tfidf_correct'] & ~df['indobert_correct'] & ~df['coteaching_correct']].copy()

print(f"Jumlah sampel yang SEMUA MODEL salah: {len(all_wrong):,} ({len(all_wrong)/len(df)*100:.1f}%)")
print(f"\nDistribusi sektor pada 'hard samples':")
sec_dist = all_wrong['true_lv1'].value_counts()
print(sec_dist.to_string())

# ── Kelas yang paling banyak muncul di hard samples ───────────────────
print(f"\nTop 20 kelas paling banyak 'hard samples':")
hard_by_class = (
    all_wrong.groupby('true_lv5')
    .agg(hard_count=('true_lv5','count'))
    .join(df.groupby('true_lv5').size().rename('total_count'))
    .assign(hard_rate=lambda x: x['hard_count']/x['total_count'])
    .sort_values('hard_count', ascending=False)
    .head(20)
)
hard_by_class['desc'] = hard_by_class.index.map(lv5_to_desc).str[:60]
print(hard_by_class.to_string())

# ── Contoh hard samples ───────────────────────────────────────────────
print("\n--- 10 Contoh Hard Samples ---")
sample_cols = ['text_joined','true_lv5','true_desc','pred_tfidf','pred_indobert','pred_coteaching']
print(all_wrong[sample_cols].head(10).to_string(index=False))

# ── Plot: Hard rate vs jumlah sampel per kelas ────────────────────────
class_stats = (
    df.groupby('true_lv5')
    .agg(
        n_total=('true_lv5','count'),
        n_hard=('combo', lambda x: (x=='000').sum()),
        acc_ct=('coteaching_correct','mean'),
    )
    .reset_index()
)
class_stats['hard_rate'] = class_stats['n_hard'] / class_stats['n_total']

fig, ax = plt.subplots(figsize=(9, 5))
scatter = ax.scatter(
    class_stats['n_total'], class_stats['hard_rate'],
    c=class_stats['acc_ct'], cmap='RdYlGn',
    alpha=0.6, s=50, edgecolors='gray', linewidth=0.3
)
plt.colorbar(scatter, ax=ax, label='Co-Teaching Accuracy per Kelas')
ax.set_xlabel('Jumlah Sampel per Kelas (Support)')
ax.set_ylabel('Hard Rate (% semua model salah)')
ax.set_title('Hard Sample Rate vs Support\nWarna = Acc Co-Teaching (hijau=tinggi)', fontsize=12)
plt.tight_layout()
plt.show()

# ── Ciri-ciri teks hard samples ───────────────────────────────────────
all_wrong['text_len'] = all_wrong['text_joined'].str.len()
easy = df[df['coteaching_correct']].copy()
easy['text_len'] = easy['text_joined'].str.len()

print(f"\nRata-rata panjang teks:")
print(f"  Hard samples (semua salah): {all_wrong['text_len'].mean():.1f} karakter")
print(f"  Easy samples (CT benar)   : {easy['text_len'].mean():.1f} karakter")
