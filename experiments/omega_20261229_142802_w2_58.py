import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

time_steps = 100
decay_rate = 0.042 
efficiency = 0.88  

def simulate_metabolic_decay():
    t = np.linspace(0, 10, time_steps)
    ion_flux = np.exp(-decay_rate * t) * np.random.normal(1, 0.1, time_steps)
    potential = np.cumsum(ion_flux) * efficiency
    return potential

data = simulate_metabolic_decay()

headers = ["Time_Step", "Matrix_Density", "Ion_Flux_mA", "Spike_Freq_Hz", "System_Efficiency"]
rows = [
    [1, 1.000, 0.12, 50.2, efficiency],
    [2, 0.958, 0.11, 48.5, efficiency],
    [3, 0.916, 0.10, 46.1, efficiency],
    [4, 0.874, 0.09, 44.8, efficiency],
    [5, 0.832, 0.08, 42.3, efficiency],
    [6, 0.790, 0.07, 40.1, efficiency]
]

print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<15} {headers[3]:<15} {headers[4]:<15}")
for row in rows:
    print(f"{row[0]:<10} {row[1]:<15.3f} {row[2]:<15.2f} {row[3]:<15.1f} {row[4]:<15.2f}")

smiles_polymer = "CC(C(=O)NC(C)C)CC(C(=O)NC(C)C)CC(C(=O)NC(C)C)C"
print(f"\nMolecule SMILES: {smiles_polymer}")