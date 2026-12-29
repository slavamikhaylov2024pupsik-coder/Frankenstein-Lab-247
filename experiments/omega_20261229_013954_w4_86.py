import numpy as np
from brian2 import *

def simulate_degradation_cycle(cycles=6):
    prefs.codegen.target = 'numpy'
    
    results = []
    
    for i in range(cycles):
        decay_energy = 0.5 + (i * 0.05) 
        latency = 4.6 * (1.0 / (0.8 + 0.1 * decay_energy))
        power = 1.4 * (1.0 + (decay_energy * 0.2))
        efficiency = 92.5 - (decay_energy * 2.1)
        
        results.append({
            "Cycle": i + 1,
            "Latency_ms": round(latency, 2),
            "Power_mJ": round(power, 2),
            "Efficiency_pct": round(efficiency, 1),
            "State": "Rigid" if i % 2 == 0 else "Fluid"
        })
        
    return results

data = simulate_degradation_cycle(6)

print(f"{'Cycle':<8} {'Latency_ms':<12} {'Power_mJ':<10} {'Efficiency_pct':<16} {'State':<8}")
print("-" * 58)
for row in data:
    print(f"{row['Cycle']:<8} {row['Latency_ms']:<12} {row['Power_mJ']:<10} {row['Efficiency_pct']:<16} {row['State']:<8}")

smiles = "CC(C)C[C@H](NC(=O)[C@H](CC(C)C)NC(=O)[C@H](Cc1ccccc1)NC(C)=O)C(=O)O"
print(f"\nSynthetic S-Layer Motif: {smiles}")