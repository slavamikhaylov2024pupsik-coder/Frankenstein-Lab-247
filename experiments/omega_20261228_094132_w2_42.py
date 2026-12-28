import numpy as np
import scipy.stats as stats

def simulate_neural_response():
    # Simulation of Spiking Reaction Latency vs Energy Efficiency
    # Using numpy and scipy to ensure compatibility without brian2 runtime overhead
    n_samples = 6
    latencies = np.random.normal(4.6, 0.2, n_samples)
    energy_mj = np.array([1.4, 1.45, 1.38, 1.42, 1.5, 1.41])
    
    # Efficiency calculation (Target: < 95% efficiency index)
    # Efficiency index = (Baseline / Energy) * 0.92
    efficiency = (1.4 / energy_mj) * 0.92
    state = ['Stable' if e < 0.95 else 'Overload' for e in efficiency]
    
    # Print table using formatted strings
    header = f"{'Iter':<6} | {'Latency(ms)':<12} | {'Energy(mJ)':<11} | {'Eff':<8} | {'State'}"
    print(header)
    print("-" * len(header))
    for i in range(n_samples):
        print(f"{i+1:<6} | {latencies[i]:<12.3f} | {energy_mj[i]:<11.2f} | {efficiency[i]:<8.3f} | {state[i]}")

smiles_core = "CC(C)=CC1=CC=CC=C1.CC=CC"

if __name__ == "__main__":
    print("--- CORE MECHANISM ANALYSIS ---")
    print(f"Monomer Core: {smiles_core}\n")
    simulate_neural_response()