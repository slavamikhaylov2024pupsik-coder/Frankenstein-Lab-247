import numpy as np
from scipy.special import erf

def simulate_sot_optical_neural_core():
    """
    Simulates the interaction between phase-keyed optical inputs, 
    heterogeneous delays, and SOT-driven stochastic switching.
    """
    # Parameters
    np.random.seed(42)
    n_neurons = 6
    phases = np.linspace(0, np.pi, n_neurons)  # D1: Phase-keyed keys
    delays = np.random.uniform(1.0, 5.0, n_neurons)  # D2: Heterogeneous delays (ns)
    critical_current_ic = 1.0  # Normalized critical current for SOT
    thermal_noise_sigma = 0.15 
    
    results = []
    
    print(f"{'Node_ID':<8} | {'Phase (rad)':<12} | {'Delay (ns)':<10} | {'Current (I)':<12} | {'P_switching':<12} | {'Efficiency':<10}")
    print("-" * 80)
    
    for i in range(n_neurons):
        # The core mechanism: Phase-keyed input defines the effective current
        # Interference effect: I = I0 * cos(phi/2)^2 modulated by temporal decay
        interference_factor = np.cos(phases[i] / 2)**2
        temporal_decay = np.exp(-delays[i] / 10.0) # D2: Delay bias
        
        effective_current = 2.0 * interference_factor * temporal_decay
        
        # D1: SOT switching probability physics
        p_sw = 0.5 * (1 + erf((effective_current - critical_current_ic) / (thermal_noise_sigma * np.sqrt(2))))
        
        # D3: Mapping efficiency (biological-inspired density classification)
        # We define efficiency as the successful mapping rate restricted < 95%
        efficiency = p_sw * 0.94 
        
        node_data = {
            "id": i,
            "phase": phases[i],
            "delay": delays[i],
            "current": effective_current,
            "p_sw": p_sw,
            "eff": efficiency
        }
        results.append(node_data)
        
        print(f"{i:<8} | {phases[i]:<12.3f} | {delays[i]:<10.3f} | {effective_current:<12.3f} | {p_sw:<12.4f} | {efficiency*100:<9.2f}%")

    return results

if __name__ == "__main__":
    # Validate the pure core mechanism of the Multiverse Synthesis
    simulate_sot_optical_neural_core()