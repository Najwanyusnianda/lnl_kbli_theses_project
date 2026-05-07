## CELL 07 — Error Pattern: "Seberapa Jauh" Kesalahan Prediksi?
## Mengukur apakah model salah di kelas tetangga (lv4) atau salah total (lv1)

def error_level(row, pred_col):
    """Seberapa jauh kesalahan: 0=benar, 1=salah di lv5 tapi lv4 benar, dst."""
    if row['true_lv5'] == row[pred_col]:
        return 0   # Benar
    # Check: lv4 sama?
    pred_lv4 = lv5_to_lv4.get(row[pred_col], '')
    pred_lv3 = lv5_to_lv3.get(row[pred_col], '')
    pred_lv2 = lv5_to_lv2.get(row[pred_col], '')
    pred_lv1 = lv5_to_lv1.get(row[pred_col], '')
    if row['true_lv4'] == pred_lv4:
        return 1   # Salah di lv5, benar di lv4 (sangat dekat)
    if row['true_lv3'] == pred_lv3:
        return 2
    if row['true_lv2'] == pred_lv2:
        return 3
    if row['true_lv1'] == pred_lv1:
        return 4   # Masih sektor yang sama
    return 5       # Salah total (beda sektor)

df['err_indobert']   = df.apply(lambda r: error_level(r, 'pred_indobert'), axis=1)
df['err_coteaching'] = df.apply(lambda r: error_level(r, 'pred_coteaching'), axis=1)
df['err_tfidf']      = df.apply(lambda r: error_level(r, 'pred_tfidf'), axis=1)

err_labels = {0: 'Benar (lv5)', 1: 'Salah di lv5 \n(lv4 sama)', 2: 'Salah di lv4\n(lv3 sama)',
              3: 'Salah di lv3\n(lv2 sama)', 4: 'Salah di lv2\n(lv1 sama)', 5: 'Salah Total\n(beda sektor)'}

# ── Distribusi error level ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
model_info = [
    ('err_tfidf',      'TF-IDF LogReg',      '#aaaaaa'),
    ('err_indobert',   'IndoBERT (EXP-03)',   '#4e9af1'),
    ('err_coteaching', 'Co-Teaching (EXP-04)','#2a9d8f'),
]

for ax, (col, label, color) in zip(axes, model_info):
    counts = df[col].value_counts().sort_index()
    pcts   = counts / len(df) * 100
    bars   = ax.bar([err_labels[k] for k in counts.index], pcts.values,
                    color=color, alpha=0.85, edgecolor='white')
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{pct:.1f}%', ha='center', fontsize=8)
    ax.set_title(label, fontweight='bold')
    ax.set_ylabel('% Sampel')
    ax.tick_params(axis='x', labelsize=8)
    ax.set_ylim(0, 70)

fig.suptitle('Distribusi "Seberapa Jauh" Kesalahan Prediksi\n'
             '(Kiri = sangat dekat dengan benar, Kanan = salah total)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# ── Summary table ──────────────────────────────────────────────────────
err_summary = pd.DataFrame({
    'Error Level': [err_labels[i] for i in range(6)],
    'TF-IDF (%)':       [(df['err_tfidf']==i).mean()*100 for i in range(6)],
    'IndoBERT (%)':     [(df['err_indobert']==i).mean()*100 for i in range(6)],
    'Co-Teaching (%)':  [(df['err_coteaching']==i).mean()*100 for i in range(6)],
})
print(err_summary.to_string(index=False))

# Pct of errors that are "catastrophic" (wrong sector)
for col, name in [('err_tfidf','TF-IDF'),('err_indobert','IndoBERT'),('err_coteaching','Co-Teaching')]:
    wrong = (df[col] > 0).sum()
    catastrophic = (df[col] == 5).sum()
    print(f"\n{name}: {catastrophic:,} catastrophic errors ({catastrophic/wrong*100:.1f}% of all errors)")
