import numpy as np
import time
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.linalg import inv

# ── Configuration ─────────────────────────────────────────────────────────────
FILE_V = r'C:\Users\ashok\Desktop\AI\Thesis\Pre-read\rec_voltages_emifreq504.9MHz_bitfreq150.0MHz_symbconf2.npy'
SIR_VALS = [3.16, -1.84, -6.84, -11.84, -16.84]
CLASSES = [3, 12, 14, 21, 25, 38, 51, 60]
TRAIN_SPLIT = 750
REG = 1e-4

def run_centroid_profiler():
    print("Loading data...")
    # Shape (5, 1000, 3, 8) -> (SIR, Trials, Traces, Symbols)
    voltages = np.load(FILE_V)
    n_sir, n_trials, n_traces, n_sym = voltages.shape

    # 1. TRAINING PHASE (Offline)
    # We use the mid-level SIR to estimate the "Average" noise shape
    t0_train = time.perf_counter()
    train_data = voltages[2, :TRAIN_SPLIT, :, :] # (750, 3, 8)
    
    # Calculate Centroids (Means)
    centroids = np.mean(train_data, axis=0) # (3, 8)
    
    # Calculate Global Precision Matrix (Whitening Matrix)
    # Pool noise from all symbols to get a robust shape
    noise_pool = []
    for s in range(n_sym):
        centered = train_data[:, :, s] - centroids[:, s]
        noise_pool.append(centered)
    
    combined_noise = np.vstack(noise_pool)
    sigma = np.cov(combined_noise, rowvar=False) + np.eye(3) * REG
    precision_matrix = inv(sigma)
    t1_train = time.perf_counter()
    
    train_time_ms = (t1_train - t0_train) * 1000

    # 2. INFERENCE & PROFILING
    ser_results = []
    latencies = []
    final_conf_matrix = np.zeros((8, 8))

    print("Starting Inference...")
    for e in range(n_sir):
        errors = 0
        test_data = voltages[e, TRAIN_SPLIT:, :, :] # (250, 3, 8)
        
        for s_true in range(n_sym):
            for t in range(250):
                query = test_data[t, :, s_true]
                
                # --- CORE CLASSIFIER LOGIC ---
                t_start = time.perf_counter()
                
                # Mahalanobis Distance to all 8 centroids
                dists = []
                for s_cand in range(n_sym):
                    diff = query - centroids[:, s_cand]
                    # d^2 = diff.T * W * diff
                    d_sq = diff.T @ precision_matrix @ diff
                    dists.append(d_sq)
                
                pred = np.argmin(dists)
                t_end = time.perf_counter()
                # -----------------------------
                
                if e == n_sir - 1: # Only log latency and CM for worst SIR
                    latencies.append((t_end - t_start) * 1e6)
                    final_conf_matrix[s_true, pred] += 1
                
                if pred != s_true:
                    errors += 1
        
        ser = (errors / (250 * 8)) * 100
        ser_results.append(ser)

    # 3. METRICS CALCULATION
    mean_lat = np.mean(latencies)
    throughput = 1e6 / mean_lat
    # Memory: 8 centroids (3*8) + 1 Precision Matrix (3*3)
    mem_bytes = (centroids.nbytes + precision_matrix.nbytes)
    
    # FLOPs Estimate per symbol: 
    # For each of 8 symbols: (diff: 3) + (Mat-Vec: 3*3 mult + 3*2 add) + (Dot: 3 mult + 2 add)
    # Total ~ 8 * 20 = 160 FLOPs
    flops_per_sym = 8 * (3 + 9 + 6 + 3 + 2) 

    # 4. REPORTING
    print("\n" + "="*40)
    print("      EDGE-OPTIMIZED RESULTS")
    print("="*40)
    for i, sir in enumerate(SIR_VALS):
        print(f"SIR: {sir:>6} dB | SER: {ser_results[i]:>6.3f} %")
    
    print("-" * 40)
    print(f"Training Time:     {train_time_ms:.2f} ms")
    print(f"Model RAM:         {mem_bytes/1024:.3f} KB (Tiny!)")
    print(f"Inference Latency: {mean_lat:.2f} μs")
    print(f"Throughput:        {throughput:.0f} sym/sec")
    print(f"Compute Cost:      {flops_per_sym} FLOPs/sym")
    print("=" * 40)

    # 5. PLOT CONFUSION MATRIX
    plt.figure(figsize=(8, 6))
    sns.heatmap(final_conf_matrix.astype(int), annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion Matrix (Centroid Method @ {SIR_VALS[-1]} dB)")
    plt.xlabel("Predicted Symbol")
    plt.ylabel("True Symbol")
    plt.show()

if __name__ == "__main__":
    run_centroid_profiler()