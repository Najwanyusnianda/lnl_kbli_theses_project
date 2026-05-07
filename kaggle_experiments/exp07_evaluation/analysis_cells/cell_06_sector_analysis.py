## CELL 06 — Analisis Sektor KBLI: Mana yang Paling Susah? (Level-1 Breakdown)

# ── Akurasi per sektor (lv1) ──────────────────────────────────────────
sector_stats = []
for sec in df['true_lv1'].dropna().unique():
    mask = df['true_lv1'] == sec
    n    = mask.sum()
    acc_tf  = df.loc[mask, 'tfidf_correct'].mean()
    acc_ib  = df.loc[mask, 'indobert_correct'].mean()
    acc_ct  = df.loc[mask, 'coteaching_correct'].mean()
    # Get a representative description
    sample_lv5 = df.loc[mask, 'true_lv5'].iloc[0]
    sector_stats.append({
        'Sektor (lv1)' : sec,
        'N Samples'    : n,
        'Acc TF-IDF'   : acc_tf,
        'Acc IndoBERT' : acc_ib,
        'Acc Co-Teaching': acc_ct,
        'Δ CT-IB'      : acc_ct - acc_ib,
    })

sector_df = pd.DataFrame(sector_stats).sort_values('Acc IndoBERT')
print("AKURASI PER SEKTOR KBLI (Level 1):")
print(sector_df.to_string(index=False))

# ── Grouped Bar Chart ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
x   = np.arange(len(sector_df))
w   = 0.27

ax.bar(x - w, sector_df['Acc TF-IDF'],       w, label='TF-IDF',       color='#aaaaaa', alpha=0.8)
ax.bar(x,     sector_df['Acc IndoBERT'],      w, label='IndoBERT',     color='#4e9af1', alpha=0.8)
ax.bar(x + w, sector_df['Acc Co-Teaching'],   w, label='Co-Teaching',  color='#2a9d8f', alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels([f"Sek-{s}" for s in sector_df['Sektor (lv1)']], rotation=45, ha='right')
ax.set_ylabel('Accuracy (Level 5)')
ax.set_ylim(0, 1.0)
ax.set_title('Akurasi per Sektor KBLI (Level 1)\nTiap batang = akurasi lv5 dalam sektor tersebut', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Color-code delta
for i, (_, row) in enumerate(sector_df.iterrows()):
    color = 'green' if row['Δ CT-IB'] > 0 else 'red'
    ax.text(x[i] + w, row['Acc Co-Teaching'] + 0.01,
            f"{row['Δ CT-IB']:+.3f}", ha='center', fontsize=7, color=color)

plt.tight_layout()
plt.show()

# ── Hardest sectors ───────────────────────────────────────────────────
print("\n5 Sektor TERSULIT (Acc IndoBERT terendah):")
print(sector_df.head(5)[['Sektor (lv1)', 'N Samples', 'Acc IndoBERT', 'Acc Co-Teaching', 'Δ CT-IB']].to_string(index=False))
print("\n5 Sektor TERMUDAH:")
print(sector_df.tail(5)[['Sektor (lv1)', 'N Samples', 'Acc IndoBERT', 'Acc Co-Teaching', 'Δ CT-IB']].to_string(index=False))
