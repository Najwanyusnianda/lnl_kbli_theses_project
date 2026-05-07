## CELL 03 — Training Dynamics: Loss & Val F1 per Epoch

train03 = pd.read_csv('../../result/exp-03/baseline_std_train_log.csv')
train04 = pd.read_csv('../../result/exp-04/coteaching_han_train_log.csv')

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ── Plot 1: Train Loss ─────────────────────────────────────────────────
ax = axes[0]
ax.plot(train03['epoch'], train03['train_loss'],
        color='#4e9af1', marker='o', label='IndoBERT (EXP-03) Train Loss', linewidth=2)
ax.plot(train04['epoch'], train04['train_loss_A'],
        color='#2a9d8f', marker='^', linestyle='--', label='Co-Teaching Model A Train Loss', linewidth=2)
ax.plot(train04['epoch'], train04['train_loss_B'],
        color='#e76f51', marker='s', linestyle=':', label='Co-Teaching Model B Train Loss', linewidth=2)

ax.set_xlabel('Epoch')
ax.set_ylabel('Training Loss')
ax.set_title('Training Loss per Epoch', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.4)

# ── Plot 2: Validation F1 ──────────────────────────────────────────────
ax = axes[1]
ax.plot(train03['epoch'], train03['val_macro_f1'],
        color='#4e9af1', marker='o', label='IndoBERT Val Macro F1 (EXP-03)', linewidth=2)
ax.plot(train04['epoch'], train04['val_f1_ensemble'],
        color='#2a9d8f', marker='^', label='Co-Teaching Ensemble Val F1 (EXP-04)', linewidth=2)
ax.plot(train04['epoch'], train04['val_f1_A'],
        color='#2a9d8f', marker=None, linestyle=':', alpha=0.5, label='Co-Teaching Model A')
ax.plot(train04['epoch'], train04['val_f1_B'],
        color='#e76f51', marker=None, linestyle=':', alpha=0.5, label='Co-Teaching Model B')

# Annotate keep_rate changes
for _, row in train04.iterrows():
    if row['epoch'] == 2:
        ax.axvline(x=row['epoch'], color='gray', linestyle='--', alpha=0.5)
        ax.text(row['epoch']+0.1, 0.50, 'keep_rate\ndrop to 0.9→0.8', fontsize=8, color='gray')

ax.set_xlabel('Epoch')
ax.set_ylabel('Val Macro F1')
ax.set_title('Validation Macro F1 per Epoch', fontsize=12, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.4)

fig.suptitle('Dinamika Training: EXP-03 vs EXP-04', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print(f"\nEXP-03 Final Epoch Val F1 : {train03['val_macro_f1'].iloc[-1]:.4f}")
print(f"EXP-03 Best Val F1        : {train03['val_macro_f1'].max():.4f} (epoch {train03['val_macro_f1'].idxmax()+1})")
print(f"EXP-04 Final Ensemble F1  : {train04['val_f1_ensemble'].iloc[-1]:.4f}")
print(f"EXP-04 Best Ensemble F1   : {train04['val_f1_ensemble'].max():.4f} (epoch {train04['val_f1_ensemble'].idxmax()+1})")
print("EXP-04 Keep Rate schedule :", train04[['epoch','keep_rate']].to_string(index=False))

