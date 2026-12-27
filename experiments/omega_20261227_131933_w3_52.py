import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

degradation_rate = 0.04 
efficiency = 0.92 

def simulate_system(hours):
    results = []
    headers = ["Hour", "Energy_MJ", "Spikes", "Viscosity_Pa_s", "Efficiency"]
    results.append(headers)
    
    for t in range(hours):
        energy_available = 100 * ((1 - degradation_rate) ** t)
        spike_count = int(energy_available * efficiency)
        viscosity = 1.0 + (t * 0.05)
        
        results.append([
            str(t), 
            f"{energy_available:.2f}", 
            str(spike_count), 
            f"{viscosity:.2f}", 
            str(efficiency)
        ])
    return results

data = simulate_system(6)

for row in data:
    print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<7} | {row[3]:<15} | {row[4]:<10}")

alginate_fragment = "OC[C@H]1O[C@H](C(=O)O)[C@@H](O)[C@@H]1O"
print(f"\nStructural Scaffold SMILES: {alginate_fragment}")