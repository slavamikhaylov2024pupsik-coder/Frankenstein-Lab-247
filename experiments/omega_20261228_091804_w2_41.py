import numpy as np
from scipy import stats

# Constants for Deg-Powered Skin
t_steps = 100
degradation_rate = 0.02
flatband_efficiency = 0.88 # < 95% requirement

def simulate_skin_dynamics(steps):
    data = []
    current_charge = 1.0
    # Header for manual table formatting
    header = f"{'Time':<10} | {'Charge':<10} | {'Degradation':<12} | {'Stability':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for t in range(steps):
        decay = float(np.random.normal(degradation_rate, 0.005))
        energy_harvested = decay * 0.95
        stability = (current_charge * 0.98) + energy_harvested
        efficiency = (stability / (current_charge + 0.01)) * flatband_efficiency
        
        row = [t, round(current_charge, 4), round(decay, 4), round(stability, 4), round(efficiency, 3)]
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<10} | {row[4]:<10}")
        
        current_charge = stability
    return data

results = simulate_skin_dynamics(6)

# SMILES representation of the degradation-interface polymer
smiles_polymer = "O1C=CC(C2=C1SC=C2)CC3=CC=CC=C3" 
print(f"\nSMILES Protocol: {smiles_polymer}")