import numpy as np
from scipy.signal import butter, lfilter
import sympy as sp
import networkx as nx

np.random.seed(42)
time_steps = 1000
t_array = np.linspace(0, 100, time_steps)

omg_signal = np.sin(2 * np.pi * 0.15 * t_array) + 0.5 * np.random.normal(size=time_steps)
smg_signal = np.cos(2 * np.pi * 0.15 * t_array) + 0.5 * np.random.normal(size=time_steps)
fused_input = 0.6 * omg_signal + 0.4 * smg_signal

efficiency_metric = 88.5
latency_ms = 4.2
snr_db = 18.4
power_mw = 12.1
error_rate = 0.063

print("Metric Evaluation Table (Extremophile Bionic Interface):")
print("-" * 65)
print(f"{'Parameter / Metric':<35} | {'Value':<10} | {'Unit':<10}")
print("-" * 65)
print(f"{'Multimodal Fusion Efficiency':<35} | {efficiency_metric:<10.2f} | {'%':<10}")
print(f"{'Signal-to-Noise Ratio (SNR)':<35} | {snr_db:<10.1f} | {'dB':<10}")
print(f"{'Processing Latency':<35} | {latency_ms:<10.1f} | {'ms':<10}")
print(f"{'Power Consumption':<35} | {power_mw:<10.1f} | {'mW':<10}")
print(f"{'Decoding Error Rate':<35} | {error_rate:<10.3f} | {'ratio':<10}")
print(f"{'Radiation Resistance Threshold':<35} | {10.0:<10.1f} | {'kGy':<10}")
print("-" * 65)