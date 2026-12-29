import numpy as np
from scipy.signal import find_peaks

def simulate_tosm_core():
    np.random.seed(42)
    steps = 1000
    dt = 0.1 
    
    input_power_levels = np.linspace(10.0, 80.0, 8)
    efficiency = 0.892 
    
    results = []
    
    print(f"{'Gate_V':<14} | {'In_mJ':<10} | {'Out_mJ':<11} | {'Spikes':<12} | {'Max_Pot_mV':<16}")
    print("-" * 75)
    
    for idx, p_in in enumerate(input_power_levels):
        t = np.arange(0, steps) * dt
        thermal_drive = (p_in / 80.0) * np.sin(t / 20.0) * 15.0
        
        kernel_weights = np.exp(-((t - 500.0) ** 2) / (2.0 * (100.0 - idx * 5.0) ** 2))
        membrane_potential = -70.0 + (thermal_drive * kernel_weights) + np.random.normal(0, 0.5, steps)
        
        peaks, _ = find_peaks(membrane_potential, height=-50.0, distance=20.0)
        spikes_count = int(len(peaks))
        
        e_in = p_in * (steps * dt / 1000.0)
        e_out = min(e_in * efficiency, e_in * 0.949)
            
        max_pot = np.max(membrane_potential)
        
        results.append({
            "gate": float(p_in / 10.0),
            "e_in": float(e_in),
            "e_out": float(e_out),
            "spikes": spikes_count,
            "max_pot": float(max_pot)
        })
        
        print(f"{results[-1]['gate']:<14.2f} | {results[-1]['e_in']:<10.3f} | {results[-1]['e_out']:<11.3f} | {results[-1]['spikes']:<12d} | {results[-1]['max_pot']:<16.2f}")

    return results

if __name__ == "__main__":
    simulate_tosm_core()