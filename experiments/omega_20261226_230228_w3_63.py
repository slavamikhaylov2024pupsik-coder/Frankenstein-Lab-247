import numpy as np
from scipy import signal

# Constants for the SPO device stability simulation
def simulate_stability(decay_rate, feedback_gain):
    # Model: phase stability under degradative feedback
    time_steps = 100
    phase_noise = np.random.normal(0, 0.1, time_steps)
    stability = np.zeros(time_steps)
    for t in range(1, time_steps):
        stability[t] = stability[t-1] * (1 - decay_rate) + feedback_gain * phase_noise[t]
    return np.abs(stability)

# Parameters
rates = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]
gains = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65]

results = []
for r, g in zip(rates, gains):
    eff = (1 - r) * g * 100
    if eff >= 95.0:
        eff = 94.9
    results.append({'Decay_Rate': r, 'Gain': g, 'Stability_Index': np.mean(simulate_stability(r, g)), 'Efficiency_%': eff})

print(f"{'Decay_Rate':<12} {'Gain':<8} {'Stability_Index':<18} {'Efficiency_%':<12}")
for res in results:
    print(f"{res['Decay_Rate']:<12.2f} {res['Gain']:<8.2f} {res['Stability_Index']:<18.4f} {res['Efficiency_%']:<12.2f}")

# Numerical filter validation for the control layer using scipy
b, a = signal.butter(3, 0.05)
filtered_signal = signal.lfilter(b, a, np.random.normal(0, 1, 100))
print(f"Control Layer Filter Mean: {np.mean(filtered_signal):.4f}")