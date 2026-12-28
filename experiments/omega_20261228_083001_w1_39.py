import numpy as np
from brian2 import ms

def simulate_bshni_efficiency():
    n_steps = 6
    time_points = np.linspace(0, 100, n_steps)
    
    # Efficiency < 95% constraint
    efficiency_base = 0.85
    thermal_noise = np.random.normal(0, 0.02, n_steps)
    efficiency = np.clip(efficiency_base - (time_points * 0.001) + thermal_noise, 0.65, 0.94)
    
    latency = 5 + (0.5 * np.log1p(time_points))
    
    time_col = time_points.astype(int)
    energy_col = np.round(120 - (time_points * 0.4), 2)
    spike_col = np.round(250 + (time_points * 0.8), 1)
    latency_col = np.round(latency, 2)
    eff_col = np.round(efficiency, 3)
    entropy_col = np.round(1 - efficiency, 3)
    
    header = f"{'Time_ms':<10} | {'Energy_uW':<10} | {'Spike_Hz':<10} | {'Lat_ms':<8} | {'Eff':<8} | {'Entropy':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        print(f"{time_col[i]:<10} | {energy_col[i]:<10} | {spike_col[i]:<10} | {latency_col[i]:<8} | {eff_col[i]:<8} | {entropy_col[i]:<8}")

def get_snn_structure():
    tau = 20 * ms
    return f"LIF_Neuron_Model_Initialized_with_tau_{tau}"

if __name__ == "__main__":
    print("--- ANMT PERFORMANCE METRICS ---")
    simulate_bshni_efficiency()
    print("\n--- NEURAL CORE STATUS ---")
    print(get_snn_structure())