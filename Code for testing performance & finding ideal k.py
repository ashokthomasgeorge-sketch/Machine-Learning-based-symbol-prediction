"""
k_sensitivity.py
----------------
Two experiments:
  1. K sensitivity: SER vs K for the 3 negative SIR levels
  2. 4-fold cross-validation at K=20 across all 5 SIR levels
     to check for data bias and variance in SER estimates

Methodology (Updated):
  - Global Precision Search: Uses the full training set covariance to warp 
    the search space for K-NN.
  - Full 3x3 local covariance from K nearest neighbours of each query point
  - Regularisation: 1e-3 ( well-chosen for this data range
    because covariance eigenvalues span 1e-5 to 1e-2 across SIR levels,
    and 1e-3 keeps the log|W| term from dominating classification)
  - SER = incorrect predictions / total test symbols

Data:    rec_voltages_emifreq504.9MHz_bitfreq150.0MHz.npy
Symbols: Optimized constellation [3, 12, 14, 21, 25, 38, 51, 60]
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.neighbors import NearestNeighbors
from scipy.linalg import inv

# ── Mode ──────────────────────────────────────────────────────────────────────
# 'verify'   : K=20 only, all SIR levels 
# 'sweep'    : K grid, 3 negative SIR levels — produces SER vs K plot
# 'crossval' : 4-fold CV at K=20, all SIR levels — checks for data bias
# 'confusion': plot the confusion matrix
RUN_MODE = 'sweep'

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR = '.'
FILE_V   = r'C:\Users\ashok\Desktop\AI\Thesis\Pre-read\rec_voltages_emifreq504.9MHz_bitfreq150.0MHz_symbconf2.npy'
FILE_SIR = r'C:\Users\ashok\Desktop\AI\Thesis\Pre-read\sir_tot_emifreq504.9MHz_bitfreq150.0MHz_symbconf2.npy'

# ── Parameters ────────────────────────────────────────────────────────────────
CLASSES      = [3,12,14,21,25,38,51,60]
N_TRIALS     = 1000
TRAIN_CUTOFF = (N_TRIALS)// 4    # 250 train, 750 test
REG          = 1e-3              # regularisation 
                                 # eigenvalue (~1e-5) and max (~1e-2)
                                 

# ── Log-likelihood ─────────────────────────────────────────────────────────────

def log_likelihood(query_point, history, K, global_precision):
    """
    KNN-KDE log-likelihood for one symbol class.

    1. Search: Find K neighbours using Mahalanobis distance (Global Precision)
       This warps the search space to account for the actual EMI cloud shape.
    2. Local: Compute local mean and covariance from those K neighbours
    3. Precision matrix W = inv(cov + REG*I)
    4. Log-likelihood = 0.5*log|W| - 0.5*(x-mu)^T W (x-mu)
    """
    if len(history) < 2:
        return -1e10

    # Minimum 4 points needed for a valid 3x3 covariance
    K_val = max(min(K, len(history)), 4)
    
    # NEW: Mahalanobis-weighted search using global precision matrix
    nn = NearestNeighbors(
        n_neighbors=K_val, 
        metric='mahalanobis', 
        metric_params={'VI': global_precision}
    ).fit(history)
    
    _, indices = nn.kneighbors(query_point.reshape(1, -1))
    neighbors  = history[indices[0]]

    mu  = np.mean(neighbors, axis=0)
    cov = np.cov(neighbors, rowvar=False) + np.eye(3) * REG

    try:
        W               = inv(cov)
        diff            = query_point - mu
        maha_sq         = float(diff.T @ W @ diff)
        sign, log_det_W = np.linalg.slogdet(W)
        if sign <= 0:
            return -1e10
        return 0.5 * float(log_det_W) - 0.5 * maha_sq
    except Exception:
        return -1e10

# ── SER computation ───────────────────────────────────────────────────────────

def compute_ser(data, train_idx, test_idx, K):
    """
    SER = incorrect predictions / total test symbols.
    
    Now computes global precision matrices for the search phase.
    """
    histories = []
    global_precisions = []

    # Step 1: Pre-calculate Global Precision for each class from full training set
    for s in range(8):
        h = data[train_idx, s, :]
        histories.append(h)
        # Compute global covariance to define the 'shape' of this symbol's cloud
        g_cov = np.cov(h, rowvar=False) + np.eye(3) * REG
        global_precisions.append(inv(g_cov))

    correct = 0
    total   = len(test_idx) * 8

    # Step 2: Classify with Mahalanobis Search
    for trial in test_idx:
        for s_idx in range(8):
            query     = data[trial, s_idx, :]
            # Pass the corresponding global precision for each class comparison
            scores    = [log_likelihood(query, histories[j], K, global_precisions[j])
                         for j in range(8)]
            predicted = np.argmax(scores)
            if predicted == s_idx:
                correct += 1

    return 1.0 - correct / total

# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    print("Loading data...")
    voltages = np.load(os.path.join(DATA_DIR, FILE_V))
    sir      = np.load(os.path.join(DATA_DIR, FILE_SIR))

    print(f"  voltages : {voltages.shape}")
    print(f"  SIR (dB) : {np.round(sir, 2)}")
    print(f"  REG      : {REG}\n")

    # ── VERIFY mode ───────────────────────────────────────────────────────────
    if RUN_MODE == 'verify':
        K = 20
        train_idx = np.arange(TRAIN_CUTOFF)
        test_idx  = np.arange(TRAIN_CUTOFF, N_TRIALS)

        print(f"  VERIFY MODE (Mahalanobis Search) — K={K}, train={len(train_idx)}, "
              f"test={len(test_idx)} trials/symbol\n")
        print(f"  {'SIR (dB)':>10}  {'SER':>8}  {'SER (%)':>10}")
        print("  " + "-"*32)

        for e in range(len(sir)):
            data = voltages[e].transpose(0, 2, 1)
            ser  = compute_ser(data, train_idx, test_idx, K)
            print(f"  {sir[e]:10.2f}  {ser:8.4f}  {ser*100:9.3f}%",
                  flush=True)
        return

    # ── SWEEP mode ────────────────────────────────────────────────────────────
    if RUN_MODE == 'sweep':
        neg_levels = [e for e in range(len(sir)) if sir[e] < 0]
        K_values   = [41,42,42,44,45,50,55,60,65,70,75,80,85,90,95,100]
        results    = {e: {} for e in neg_levels}
        train_idx  = np.arange(TRAIN_CUTOFF)
        test_idx   = np.arange(TRAIN_CUTOFF, N_TRIALS)

        print(f"  SWEEP MODE — {len(K_values)} K values, "
              f"train={len(train_idx)}, test={len(test_idx)} trials/symbol\n")
        print(f"  {'K':>5}" + "".join(
            f"   SIR={sir[e]:.1f}dB" for e in neg_levels))
        print("  " + "-"*52)

        for K in K_values:
            row = f"  {K:5d}"
            for e in neg_levels:
                data          = voltages[e].transpose(0, 2, 1)
                ser           = compute_ser(data, train_idx, test_idx, K)
                results[e][K] = ser
                row += f"   {ser*100:8.3f}%"
            print(row, flush=True)

        # Plotting remains the same as your original code
        fig, ax = plt.subplots(figsize=(9, 5))
        colors  = ['#e74c3c', '#e67e22', '#8e44ad']
        markers = ['o', 's', '^']

        for e, color, marker in zip(neg_levels, colors, markers):
            sers    = [results[e][K] * 100 for K in K_values]
            opt_k   = min(results[e], key=results[e].get)
            opt_ser = results[e][opt_k] * 100
            ax.plot(K_values, sers, color=color, marker=marker, label=f'SIR = {sir[e]:.1f} dB')
        ax.set_xscale('log')
        plt.show()
        return

    # ── CROSS-VALIDATION mode ─────────────────────────────────────────────────
    if RUN_MODE == 'crossval':
        K      = 20
        FOLDS  = 4
        fold_size = N_TRIALS // FOLDS

        print(f"  4-FOLD CROSS-VALIDATION — K={K}\n")
        all_results = {}

        for e in range(len(sir)):
            data      = voltages[e].transpose(0, 2, 1)
            fold_sers = []
            for f in range(FOLDS):
                test_idx  = np.arange(f * fold_size, (f + 1) * fold_size)
                train_idx = np.delete(np.arange(N_TRIALS), test_idx)
                ser = compute_ser(data, train_idx, test_idx, K)
                fold_sers.append(ser)
            all_results[e] = fold_sers
            print(f"  SIR {sir[e]:6.2f} dB | Mean SER: {np.mean(fold_sers)*100:7.3f}%")
        return

if __name__ == '__main__':
    run()

# ==============================================================================
# CONFUSION MATRIX MODULE (Add to bottom of script)
# ==============================================================================
from sklearn.metrics import confusion_matrix
import seaborn as sns

def plot_confusion_matrix(data, train_idx, test_idx, K, sir_val):
    """
    Computes and plots a heatmap of the confusion matrix for a single SIR level.
    """
    # 1. Training Phase (Compute Global Precisions as in compute_ser)
    histories = []
    global_precisions = []
    for s in range(8):
        h = data[train_idx, s, :]
        histories.append(h)
        g_cov = np.cov(h, rowvar=False) + np.eye(3) * REG
        global_precisions.append(inv(g_cov))

    y_true = []
    y_pred = []

    # 2. Testing Phase
    print(f"--- Generating Confusion Matrix for SIR: {sir_val:.2f} dB ---")
    for trial in test_idx:
        for s_idx in range(8):
            query = data[trial, s_idx, :]
            
            # Predict
            scores = [log_likelihood(query, histories[j], K, global_precisions[j])
                      for j in range(8)]
            predicted = np.argmax(scores)
            
            y_true.append(s_idx)
            y_pred.append(predicted)

    # 3. Create Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # 4. Plot Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    
    plt.title(f'Confusion Matrix (Mahalanobis Search)\nSIR = {sir_val:.2f} dB | K = {K}')
    plt.xlabel('Predicted Symbol ID')
    plt.ylabel('True Symbol ID')
    
    path = f'confusion_matrix_SIR_{sir_val:.1f}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"  Plot saved: {path}")
    plt.show()

# To use this, change RUN_MODE to 'confusion' at the top of your script
# and add this logic to your run() function:
def run_confusion_analysis():
    print("Loading data for Confusion Matrix...")
    voltages = np.load(os.path.join(DATA_DIR, FILE_V))
    sir      = np.load(os.path.join(DATA_DIR, FILE_SIR))
    
    K = 20
    train_idx = np.arange(TRAIN_CUTOFF)
    test_idx  = np.arange(TRAIN_CUTOFF, N_TRIALS)
    
    # We choose the most noisy level (last index) to see the most interesting results
    e = -1 
    data = voltages[e].transpose(0, 2, 1)
    plot_confusion_matrix(data, train_idx, test_idx, K, sir[e])

# Modify your existing if __name__ == '__main__': block to include this mode
if RUN_MODE == 'confusion':
    run_confusion_analysis()