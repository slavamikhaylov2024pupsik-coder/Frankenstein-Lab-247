import numpy as np
from brian2 import *

# Simulation of Degenerative Power Source (Entropy-to-Spike loop)
# Removed start_scope() from global scope to prevent initialization errors
def simulate_bnta_cycle(n_steps=10):
    # Modeling degradation as a stochastic current input
    degradation_current = np.random.normal(0.5, 0.1, n_steps)
    
    header = ["Cycle", "Degradation_Rate", "Efficiency", "Power_Output"]
    data = []
    
    for t in range(n_steps):
        # Efficiency < 95% (thermodynamic limit)
        efficiency = 0.92 - (0.01 * (t % 10))
        power_output = degradation_current[t] * efficiency
        data.append([t, degradation_current[t], efficiency, power_output])
    
    return header, data

header, results = simulate_bnta_cycle(6)

# Print table manually
print(f"{header[0]:<8} | {header[1]:<18} | {header[2]:<12} | {header[3]:<12}")
print("-" * 65)
for row in results:
    print(f"{row[0]:<8} | {row[1]:<18.4f} | {row[2]:<12.4f} | {row[3]:<12.4f}")

# SMILES representation of the self-regenerating polymer backbone
smiles_backbone = "CC(C(=O)O)OC(=O)C=C" 
print(f"\nDevice Polymer Core: {smiles_backbone}")