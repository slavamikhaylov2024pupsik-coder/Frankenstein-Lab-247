import numpy as np
from scipy.signal import butter, lfilter

np.random.seed(42)
duration = 100 
dt = 0.1 

time_vec = np.arange(0, duration, dt) * 1e-3
emg_signal = np.sin(2 * np.pi * 15 * time_vec) + 0.3 * np.random.randn(len(time_vec))

def evaluate_heterointegration(twist_angles, nucleation_etch_depths):
    results = []
    for theta, depth in zip(twist_angles, nucleation_etch_depths):
        defect_factor = np.exp(-depth / 50.0)
        flat_band_factor = 1.0 - abs(theta - 1.1) / 1.1
        flat_band_factor = max(0.0, flat_band_factor)
        
        efficiency = min(92.5, 70.0 + 15.0 * defect_factor + 7.0 * flat_band_factor)
        snr_improvement = 12.4 * defect_factor + 5.1 * flat_band_factor
        adaptation_latency = 14.2 * (1.1 - flat_band_factor) + 2.3 * (depth / 100.0)
        
        results.append({
            'Twist_Angle_deg': round(theta, 2),
            'Etch_Depth_nm': round(depth, 1),
            'Defect_Factor': round(defect_factor, 3),
            'Flat_Band_Score': round(flat_band_factor, 3),
            'Signal_Efficiency_pct': round(efficiency, 2),
            'SNR_Gain_dB': round(snr_improvement, 2),
            'Adaptation_Latency_ms': round(adaptation_latency, 2)
        })
    return results

angles = [0.5, 0.8, 1.1, 1.5, 2.0, 3.0]
depths = [120.0, 80.0, 10.0, 5.0, 2.0, 1.0]

results_data = evaluate_heterointegration(angles, depths)

print("=== OMEGA_POINT_COLLAPSE: NT-NCI PERFORMANCE AUDIT ===")
header = f"{'Twist_Angle_deg':<18} | {'Etch_Depth_nm':<15} | {'Defect_Factor':<15} | {'Flat_Band_Score':<17} | {'Signal_Efficiency_pct':<23} | {'SNR_Gain_dB':<13} | {'Adaptation_Latency_ms':<23}"
print(header)
print("-" * len(header))

for row in results_data:
    print(f"{row['Twist_Angle_deg']:<18} | "
          f"{row['Etch_Depth_nm']:<15} | "
          f"{row['Defect_Factor']:<15} | "
          f"{row['Flat_Band_Score']:<17} | "
          f"{row['Signal_Efficiency_pct']:<23} | "
          f"{row['SNR_Gain_dB']:<13} | "
          f"{row['Adaptation_Latency_ms']:<23}")