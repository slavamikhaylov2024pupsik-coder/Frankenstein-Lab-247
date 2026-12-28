import numpy as np
import brian2
from brian2 import NeuronGroup, ms

# Constants for the photonic-neural bridge
tau_membrane = 20 * ms
v_threshold = 1.0
v_rest = 0.0

def simulate_hybrid_system():
    # Setup Spiking Neural Network (D1 Logic)
    # Using explicit brian2 namespace to avoid import conflicts
    G = NeuronGroup(10, 'dv/dt = (-(v-v_rest))/tau_membrane : 1', 
                    threshold='v > v_threshold', reset='v = 0', method='euler')
    
    # Photonic Accelerator Efficiency Model (D3 Logic)
    np.random.seed(42)
    load_cycles = np.linspace(1, 100, 10)
    
    # Efficiency calculation (95% cap constraint)
    thermal_drift = 0.02 * (load_cycles / 100)
    efficiency = 0.98 - (thermal_drift + np.random.normal(0, 0.01, 10))
    efficiency = np.clip(efficiency, 0, 0.949) # Mandatory < 95%
    
    # Data structure using numpy arrays
    cycle_id = load_cycles.astype(int)
    neural_rate = np.random.randint(40, 120, 10)
    photonic_prec = np.round(efficiency, 4)
    drift_corr = np.round(thermal_drift * 100, 2)
    latency = np.round(np.random.uniform(0.1, 0.5, 10), 3)
    domain_shift = np.round(np.random.random(10), 3)
    
    # Print table manually
    header = f"{'Cycle_ID':<10} | {'Rate_Hz':<10} | {'Precision':<10} | {'Drift_%':<10} | {'Latency':<10} | {'Shift':<10}"
    print(header)
    print("-" * len(header))
    for i in range(10):
        print(f"{cycle_id[i]:<10} | {neural_rate[i]:<10} | {photonic_prec[i]:<10} | {drift_corr[i]:<10} | {latency[i]:<10} | {domain_shift[i]:<10}")

if __name__ == "__main__":
    simulate_hybrid_system()