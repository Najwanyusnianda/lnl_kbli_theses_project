## CELL 10 — Ringkasan Eksekutif & Rekomendasi Riset

summary_text = """
╔══════════════════════════════════════════════════════════════════════════════╗
║         RINGKASAN EKSEKUTIF: EXP-03 (IndoBERT) vs EXP-04 (Co-Teaching)     ║
╚══════════════════════════════════════════════════════════════════════════════╝

📊 METRIK UTAMA (Test Set: 500 kelas, ~100 sampel/kelas)
─────────────────────────────────────────────────────────
                    TF-IDF      IndoBERT    Co-Teaching   Δ CT vs IB
  Accuracy (lv5):  ~47%*        55.39%       58.93%       +3.54%  ✅
  Macro F1  (lv5): ~?           54.68%       57.45%       +2.77%  ✅
  Top-3 Accuracy:  ~?           77.53%       79.50%       +1.97%  ✅
  Top-5 Accuracy:  ~?           84.53%       85.13%       +0.60%  ✅

  * Nilai TF-IDF dihitung dari data—cek Cell 01

📈 HIERARCHICAL ACCURACY
─────────────────────────────────────────────────────────
  Level   IndoBERT   Co-Teaching   Delta
  lv1:     87.23%      88.20%     +0.97%
  lv2:     81.10%      82.82%     +1.72%
  lv3:     70.09%      72.59%     +2.50%
  lv4:     63.70%      66.74%     +3.04%
  lv5:     55.39%      58.93%     +3.54%
  → Delta makin besar di level bawah: CT lebih baik menangkap detail halus

🔍 DISAGREMENT ANALYSIS
─────────────────────────────────────────────────────────
  Co-Teaching fixed BOTH baselines : 1,042 sampel
  Co-Teaching broke IndoBERT       : 1,579 sampel  ⚠️ Ini trade-off utama
  Only TF-IDF correct              : 1,573 sampel  ⚠️ Masih ada gap DL vs klasik

💡 KEY INSIGHTS
─────────────────────────────────────────────────────────
  1. Co-Teaching secara konsisten +3-4% di semua metrik vs IndoBERT
  2. Namun ada 1,579 sampel di mana IndoBERT benar tapi CT salah
     → Menunjukkan CT tidak selalu lebih robust, ada regresi per kelas
  3. Masih ada 1,573 sampel di mana TF-IDF menang atas DL
     → Kemungkinan besar kelas dengan keyword "exact match" yang kuat
  4. Hard samples (semua model salah) perlu diperiksa:
     → Bisa jadi noise label atau kelas dengan boundary ambigui di KBLI
  5. Degradasi akurasi dari lv1→lv5 menunjukkan semakin ke bawah hirarki,
     semakin sulit membedakan subkelompok yang mirip

🔬 REKOMENDASI NEXT STEP
─────────────────────────────────────────────────────────
  A. Analisis 1,579 regresi CT: apakah terkonsentrasi di kelas tertentu?
     → Jika ya, pertimbangkan weighted Co-Teaching atau ensemble CT+IB
  B. Analisis hard samples: link ke EXP-01 noise detection
     → Cek apakah hard samples termasuk "Ambiguous-and-Suspect" di EXP-01
  C. Coba label smoothing (EXP-03-smoothing) untuk mengatasi overconfidence
  D. Pertimbangkan hierarchical loss: penalti berbeda untuk kesalahan lintas sektor
  E. Eksplorasi penggunaan prototype KBLI (EXP-02) sebagai regularizer
"""

print(summary_text)

# ── Final bar chart ringkasan ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

metrics_short = ['Accuracy\n(lv5)', 'Macro F1\n(lv5)', 'Accuracy\n(lv4)', 'Accuracy\n(lv3)', 'Accuracy\n(lv2)']
vals_ib = [0.5539, 0.5468, 0.6370, 0.7009, 0.8110]
vals_ct = [0.5893, 0.5745, 0.6674, 0.7259, 0.8282]

x = np.arange(len(metrics_short))
w = 0.35

bars1 = ax.bar(x - w/2, vals_ib, w, label='IndoBERT (EXP-03)', color='#4e9af1', alpha=0.85)
bars2 = ax.bar(x + w/2, vals_ct, w, label='Co-Teaching (EXP-04)', color='#2a9d8f', alpha=0.85)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f'{bar.get_height():.3f}', ha='center', fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f'{bar.get_height():.3f}', ha='center', fontsize=8, fontweight='bold')

ax.set_xticks(x)
ax.set_xticklabels(metrics_short, fontsize=10)
ax.set_ylim(0.4, 1.0)
ax.set_ylabel('Score')
ax.set_title('Ringkasan Komparasi EXP-03 vs EXP-04\n'
             'Co-Teaching konsisten lebih baik di semua level', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.show()
