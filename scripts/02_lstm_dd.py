#!/usr/bin/env python
# ============================================================================
# 02_lstm_dd.py (v2) - PHASE 3: LSTM sequence model, two variants
# ============================================================================
# Question: does watching the *unfolding sequence* of forcing beat the RF's
# bag of lagged snapshots? We run TWO LSTMs so the comparison is airtight:
#
#   A) FORCING-ONLY  : sequence channels = [waterinput] only  (+ phase)
#        → compare against RF forcing-only (R² ≈ 0.39). Does sequence
#          STRUCTURE extract more from the same forcing than lagged values?
#   B) FORCING+STATE : sequence channels = [waterinput, N, head]  (+ phase)
#        → compare against RF state-only/both (R² ≈ 0.62-0.65). Ceiling check.
#
# Same years (train 2018-20 → test 2022-23), same sampling, 72 h windows.
# Target trained on log1p scale (extremes up to 11,520 m/yr), R² on raw scale.
#
# Setup (RTX 5090 = Blackwell, needs PyTorch >= 2.7 / CUDA 12.8):
#   pip install torch --index-url https://download.pytorch.org/whl/cu128
#
# Run from project root (~15-35 min on GPU for both variants):
#   python 02_lstm_dd.py
# ============================================================================
import numpy as np
import h5py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import r2_score, mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import time as walltime
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DATA_DIR    = Path('data')
FIG_DIR     = Path('figures/phase3'); FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR     = Path('results');        RES_DIR.mkdir(exist_ok=True)
PHASE1_CSV  = RES_DIR / 'phase2_memory_curve.csv'      # RF with state
PHASE1B_CSV = RES_DIR / 'phase1b_memory_curve.csv'     # RF forcing-only etc.

TRAIN_YEARS = [2018, 2019, 2020]
TEST_YEARS  = [2022, 2023]
ALL_YEARS   = TRAIN_YEARS + TEST_YEARS

SEQ_LEN     = 72
MELT_MONTHS = {5, 6, 7, 8, 9}
N_PER_YEAR  = 150_000
VEL_FLOOR   = 0.01

BATCH       = 4096
EPOCHS      = 25
LR          = 1e-3
HIDDEN      = 64
LAYERS      = 2
VAL_FRAC    = 0.1

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == 'cuda' else
         "  ⚠ no GPU - slow; check PyTorch cu128 install"))

plt.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 300, 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11, 'axes.linewidth': 0.8,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'font.family': 'sans-serif', 'savefig.bbox': 'tight',
})

# ----------------------------------------------------------------------------
# Step 1: Build sequence dataset (all 3 channels; variants pick a subset)
# ----------------------------------------------------------------------------
def build_year(year):
    fp = DATA_DIR / f'DD_meltinput_{year}_fs_Mash.mat'
    t0 = walltime.time()
    with h5py.File(fp, 'r') as f:
        u_b  = f['u_b'][:].astype(np.float32)
        N    = (f['N'][:] / 1e6).astype(np.float32)        # Pa → MPa
        head = (f['head'][:] / 1e3).astype(np.float32)     # m → km
        W    = f['waterinput'][:].astype(np.float32)

    n_t, n_v = u_b.shape
    hours = np.arange(n_t)
    doy = hours // 24
    month_edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    months = np.searchsorted(month_edges, doy, side='right')

    valid_t = np.where(np.isin(months, list(MELT_MONTHS)) & (hours >= SEQ_LEN))[0]
    rng = np.random.default_rng(RANDOM_STATE + year)       # same seed as RF
    cand_t = rng.choice(valid_t, size=N_PER_YEAR * 3)
    cand_v = rng.integers(0, n_v, size=N_PER_YEAR * 3)
    active = u_b[cand_t, cand_v] > VEL_FLOOR
    t_idx, v_idx = cand_t[active][:N_PER_YEAR], cand_v[active][:N_PER_YEAR]
    n = len(t_idx)

    offs = np.arange(-SEQ_LEN + 1, 1)
    T = t_idx[:, None] + offs[None, :]
    V = np.repeat(v_idx[:, None], SEQ_LEN, axis=1)
    seq = np.stack([W[T, V], N[T, V], head[T, V]], axis=-1)  # (n, SEQ_LEN, 3)

    static = np.stack([
        np.sin(2 * np.pi * (t_idx % 24) / 24),
        np.cos(2 * np.pi * (t_idx % 24) / 24),
        np.sin(2 * np.pi * (t_idx / 24) / 365),
        np.cos(2 * np.pi * (t_idx / 24) / 365),
    ], axis=-1).astype(np.float32)

    y = u_b[t_idx, v_idx].astype(np.float32)
    print(f"  {year}: {n:,} sequences | {walltime.time()-t0:.0f}s")
    return seq, static, y


print("=" * 78)
print("PHASE 3: LSTM - DATA BUILD")
print("=" * 78)
seqs, stats_, ys, tags = [], [], [], []
for yr in ALL_YEARS:
    s, st, yy = build_year(yr)
    seqs.append(s); stats_.append(st); ys.append(yy)
    tags.append(np.full(len(yy), yr))

seq_all  = np.concatenate(seqs);   del seqs
stat_all = np.concatenate(stats_); del stats_
y_all    = np.concatenate(ys)
years    = np.concatenate(tags)
train_m  = np.isin(years, TRAIN_YEARS)
test_m   = np.isin(years, TEST_YEARS)
y_log    = np.log1p(y_all).astype(np.float32)

rng = np.random.default_rng(RANDOM_STATE)
tr_idx = np.where(train_m)[0]; rng.shuffle(tr_idx)
n_val = int(len(tr_idx) * VAL_FRAC)
val_idx, fit_idx = tr_idx[:n_val], tr_idx[n_val:]
print(f"\nFit {len(fit_idx):,} | Val {len(val_idx):,} | Test {test_m.sum():,}")


class SlidingLSTM(nn.Module):
    def __init__(self, n_ch, n_static=4, hidden=HIDDEN, layers=LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(n_ch, hidden, layers, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, seq, static):
        out, _ = self.lstm(seq)
        return self.head(torch.cat([out[:, -1, :], static], dim=1)).squeeze(-1)


def run_variant(name, channels):
    """Train one LSTM using given sequence channels (0=W, 1=N, 2=head)."""
    print(f"\n{'='*78}\nVARIANT: {name}  (channels {channels})\n{'='*78}")
    ch = np.array(channels)
    seq_v = seq_all[:, :, ch]
    # normalize per-channel using TRAIN rows only
    mean = seq_v[train_m].reshape(-1, len(ch)).mean(0)
    std  = seq_v[train_m].reshape(-1, len(ch)).std(0) + 1e-6
    seq_v = (seq_v - mean) / std

    def loader(idx, shuffle):
        ds = TensorDataset(torch.from_numpy(seq_v[idx]),
                           torch.from_numpy(stat_all[idx]),
                           torch.from_numpy(y_log[idx]))
        return DataLoader(ds, batch_size=BATCH, shuffle=shuffle,
                          num_workers=2, pin_memory=(DEVICE == 'cuda'))

    model = SlidingLSTM(n_ch=len(ch)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss()

    def epoch(dl, train):
        model.train(train); tot = nobs = 0
        with torch.set_grad_enabled(train):
            for sq, st, yy in dl:
                sq, st, yy = sq.to(DEVICE), st.to(DEVICE), yy.to(DEVICE)
                pred = model(sq, st); loss = loss_fn(pred, yy)
                if train:
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
                tot += loss.item() * len(yy); nobs += len(yy)
        return tot / nobs

    dl_fit, dl_val = loader(fit_idx, True), loader(val_idx, False)
    hist, best, best_state, patience = [], np.inf, None, 0
    for ep in range(1, EPOCHS + 1):
        t0 = walltime.time()
        tr, va = epoch(dl_fit, True), epoch(dl_val, False)
        sched.step(va); hist.append((ep, tr, va)); star = ''
        if va < best - 1e-5:
            best, patience = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            star = '  *best'
        else:
            patience += 1
        print(f"  ep {ep:2d}: train={tr:.4f} val={va:.4f} "
              f"[{walltime.time()-t0:.0f}s]{star}")
        if patience >= 5:
            print("  early stop"); break
    model.load_state_dict(best_state)

    @torch.no_grad()
    def predict(idx):
        model.eval(); out = []
        for sq, st, _ in loader(idx, False):
            out.append(model(sq.to(DEVICE), st.to(DEVICE)).cpu().numpy())
        return np.expm1(np.concatenate(out))

    p = predict(np.where(test_m)[0])
    r2 = r2_score(y_all[test_m], p)
    rmse = float(np.sqrt(mean_squared_error(y_all[test_m], p)))
    print(f"  → {name}: test R² = {r2:.3f}  RMSE = {rmse:.1f} m/yr")
    return {'variant': name, 'R2_test': r2, 'RMSE_test': rmse}, p, np.array(hist)


# ----------------------------------------------------------------------------
# Step 2: Run both variants
# ----------------------------------------------------------------------------
res_fo, pred_fo, hist_fo = run_variant('LSTM forcing-only', [0])
res_fs, pred_fs, hist_fs = run_variant('LSTM forcing+state', [0, 1, 2])
pd.DataFrame([res_fo, res_fs]).to_csv(RES_DIR / 'phase3_lstm_metrics.csv',
                                      index=False)

# ----------------------------------------------------------------------------
# Step 3: Headline comparison figure (RF vs LSTM, both information regimes)
# ----------------------------------------------------------------------------
rf_forcing0 = rf_forcing72 = rf_state = rf_both = np.nan
if PHASE1B_CSV.exists():
    c = pd.read_csv(PHASE1B_CSV)
    fr = c[c['model'].str.startswith('forcing_L=')]
    rf_forcing0  = fr['R2_test'].iloc[0]
    rf_forcing72 = fr['R2_test'].iloc[-1]
    rf_state = c.loc[c['model'] == 'state_only', 'R2_test'].iloc[0]
    rf_both  = c.loc[c['model'] == 'forcing+state', 'R2_test'].iloc[0]

fig, ax = plt.subplots(figsize=(8, 4.6))
groups = ['Forcing-only', 'Forcing + state']
rf_vals  = [rf_forcing72, rf_both]
lstm_vals = [res_fo['R2_test'], res_fs['R2_test']]
x = np.arange(len(groups)); w = 0.36
b1 = ax.bar(x - w/2, rf_vals, w, label='Random Forest (72 h lags)',
            color='#90A4AE', alpha=0.95)
b2 = ax.bar(x + w/2, lstm_vals, w, label='LSTM (72 h sequence)',
            color='#1565C0', alpha=0.95)
for bars in (b1, b2):
    for b in bars:
        if np.isfinite(b.get_height()):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.008,
                    f'{b.get_height():.3f}', ha='center', fontweight='bold',
                    fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(groups)
ax.set_ylabel('Test R² (unseen years 2022–23)')
ax.set_title('Does temporal sequence structure beat lagged snapshots?')
finite_vals = [v for v in rf_vals + lstm_vals if np.isfinite(v)]
ax.set_ylim(0, max(finite_vals) + 0.12)
ax.legend(frameon=False); ax.grid(alpha=0.25, axis='y')
fig.savefig(FIG_DIR / 'rf_vs_lstm.png'); plt.close(fig)
print(f"\n✓ Saved: {FIG_DIR/'rf_vs_lstm.png'}")

# Training curves
fig, ax = plt.subplots(figsize=(6, 4))
for h, lab, col in [(hist_fo, 'forcing-only', '#1565C0'),
                    (hist_fs, 'forcing+state', '#C62828')]:
    ax.plot(h[:, 0], h[:, 2], 'o-', color=col, ms=4, label=f'{lab} val')
ax.set_xlabel('Epoch'); ax.set_ylabel('Huber loss (log-space)')
ax.set_title('LSTM training'); ax.legend(frameon=False); ax.grid(alpha=0.25)
fig.savefig(FIG_DIR / 'lstm_training_curve.png'); plt.close(fig)

# Pred vs obs for the stronger variant
fig, ax = plt.subplots(figsize=(5.5, 5))
lim = np.percentile(y_all[test_m], 99.5)
hb = ax.hexbin(y_all[test_m], pred_fs, gridsize=60, bins='log',
               cmap='Blues', mincnt=1)
ax.plot([0, lim], [0, lim], 'r--', lw=1.5)
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.set_xlabel('Observed u$_b$ (m yr$^{-1}$)')
ax.set_ylabel('Predicted u$_b$ (m yr$^{-1}$)')
ax.set_title(f'LSTM forcing+state, unseen years (R² = {res_fs["R2_test"]:.3f})')
fig.colorbar(hb, ax=ax, label='log$_{10}$ count')
fig.savefig(FIG_DIR / 'lstm_pred_vs_obs.png'); plt.close(fig)

print(f"\n✓ Done. Metrics: {RES_DIR/'phase3_lstm_metrics.csv'}")
print(f"  RF  forcing-only(72h)={rf_forcing72:.3f}  state={rf_state:.3f}  both={rf_both:.3f}")
print(f"  LSTM forcing-only={res_fo['R2_test']:.3f}  forcing+state={res_fs['R2_test']:.3f}")
