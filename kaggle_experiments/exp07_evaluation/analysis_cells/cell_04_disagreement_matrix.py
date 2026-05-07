## CELL 04 — Disagreement Matrix (Venn-style: siapa benar di mana?)

# ── 8 kategori berdasarkan kombinasi correctness ───────────────────────
df['t'] = df['tfidf_correct'].astype(int)
df['i'] = df['indobert_correct'].astype(int)
df['c'] = df['coteaching_correct'].astype(int)
df['combo'] = df['t'].astype(str) + df['i'].astype(str) + df['c'].astype(str)

combo_labels = {
    '111': '✅ Semua benar',
    '110': '⚠️ TF-IDF+IndoBERT benar, Co-Teaching salah',
    '101': '⚠️ TF-IDF+Co-Teaching benar, IndoBERT salah',
    '011': '⚠️ IndoBERT+Co-Teaching benar, TF-IDF salah',
    '100': '🔵 Hanya TF-IDF benar',
    '010': '🔵 Hanya IndoBERT benar',
    '001': '🔵 Hanya Co-Teaching benar',
    '000': '❌ Semua salah',
}

counts = df['combo'].value_counts().reindex(combo_labels.keys(), fill_value=0)
counts.index = [combo_labels[k] for k in counts.index]

total = len(df)
pcts  = (counts / total * 100).round(2)

summary = pd.DataFrame({'Count': counts, 'Pct (%)': pcts})
print("=" * 65)
print("DISAGREEMENT MATRIX — Distribusi Kombinasi Kebenaran")
print("=" * 65)
print(summary.to_string())

# ── Bar chart ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 5))
bar_colors = ['#2a9d8f','#f4a261','#e9c46a','#264653','#4e9af1','#a8dadc','#457b9d','#e63946']
bars = ax.barh(counts.index, counts.values, color=bar_colors, edgecolor='white')

for bar, (count, pct) in zip(bars, zip(counts.values, pcts.values)):
    ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
            f'{count:,} ({pct:.1f}%)', va='center', fontsize=9)

ax.set_xlabel('Jumlah Sampel')
ax.set_title('Disagreement Matrix: Siapa yang Benar pada Sampel Mana?', fontsize=13, fontweight='bold')
ax.set_xlim(0, counts.max() * 1.2)
ax.invert_yaxis()
plt.tight_layout()
plt.show()

# ── Key insights ───────────────────────────────────────────────────────
all_wrong    = counts['❌ Semua salah']
all_correct  = counts['✅ Semua benar']
ct_fixed     = counts.get('🔵 Hanya Co-Teaching benar', 0) + counts.get('⚠️ IndoBERT+Co-Teaching benar, TF-IDF salah', 0)
ct_broke     = counts.get('⚠️ TF-IDF+IndoBERT benar, Co-Teaching salah', 0) + counts.get('🔵 Hanya IndoBERT benar', 0)

print(f"\nKEY INSIGHTS:")
print(f"  Semua model benar      : {all_correct:,} ({all_correct/total*100:.1f}%)")
print(f"  Semua model salah      : {all_wrong:,} ({all_wrong/total*100:.1f}%)  ← Hard samples")
print(f"  Co-Teaching unik benar : {counts.get('🔵 Hanya Co-Teaching benar', 0):,}")
print(f"  IndoBERT unik benar    : {counts.get('🔵 Hanya IndoBERT benar', 0):,}")
print(f"  TF-IDF unik benar      : {counts.get('🔵 Hanya TF-IDF benar', 0):,}")
