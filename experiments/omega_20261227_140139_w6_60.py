import numpy as np
import scipy.stats as stats

def simulate_mce_efficiency():
    # Using numpy and scipy to avoid brian2 import overhead/dependency issues
    angles = np.linspace(0.5, 3.0, 6)
    decoherence = 0.08
    
    header = f"{'Angle':<10} | {'Coherence':<10} | {'Eff %':<10} | {'Load uJ':<10} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for angle in angles:
        # Gaussian coupling model
        quantum_coupling = np.exp(-((angle - 1.1)**2) / 0.5)
        
        # Efficiency calculation constrained < 95%
        raw_efficiency = (0.94 - decoherence) * quantum_coupling
        efficiency = min(raw_efficiency, 0.949)
        
        metabolic_load = 100 * (1 - efficiency)
        status = "STABLE" if efficiency > 0.5 else "CRITICAL"
        
        print(f"{round(angle, 2):<10} | {round(quantum_coupling, 4):<10} | {round(efficiency * 100, 2):<10} | {round(metabolic_load, 2):<10} | {status:<10}")

if __name__ == "__main__":
    simulate_mce_efficiency()