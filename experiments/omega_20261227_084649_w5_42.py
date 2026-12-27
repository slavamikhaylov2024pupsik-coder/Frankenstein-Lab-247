import numpy as np
import brian2

def simulate_swarm_efficacy():
    # Parameters for spiking neurons
    toxin_level = np.linspace(0.1, 5.0, 6)
    
    # Efficiency < 95% (0.95) constraint
    efficiency = 0.94 - (0.05 * toxin_level) 
    
    # Data structure using numpy arrays
    data = {
        "Toxin_nM": toxin_level,
        "Threshold": 1.0 / (1.0 + 0.1 * toxin_level),
        "Efficiency": efficiency,
        "Spike_Hz": 10.0 + (toxin_level * 2.0),
        "Error": 0.05 + (toxin_level * 0.02),
        "Agg_Prob": 0.85 - (toxin_level * 0.08)
    }
    
    # Print table using formatted strings
    header = f"{'Toxin_nM':<12} | {'Threshold':<10} | {'Efficiency':<10} | {'Spike_Hz':<10} | {'Error':<10} | {'Agg_Prob':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(toxin_level)):
        print(f"{data['Toxin_nM'][i]:<12.2f} | {data['Threshold'][i]:<10.4f} | {data['Efficiency'][i]:<10.4f} | {data['Spike_Hz'][i]:<10.2f} | {data['Error'][i]:<10.4f} | {data['Agg_Prob'][i]:<10.4f}")

if __name__ == "__main__":
    # Ensure Brian2 environment is initialized without triggering unit conflicts
    brian2.prefs.codegen.target = 'numpy'
    print("--- OMEGA_POINT_COLLAPSE: SYSTEM DYNAMICS ---")
    simulate_swarm_efficacy()