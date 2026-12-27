import numpy as np
from brian2 import prefs
prefs.codegen.target = 'numpy'

def simulate_actuator_cycle(steps=1000):
    # Simulating degradation vs recovery using numpy
    t = np.linspace(0, 100, steps)
    degradation = np.exp(-t/20) + 0.1 * np.sin(t)
    recovery = 0.8 * (1 - np.exp(-t/10))
    # Efficiency < 95% constraint
    efficiency = np.clip(0.94 * (recovery / (degradation + 0.1)), 0.1, 0.94)
    
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Recovery':<10} | {'Efficiency':<10} | {'Stiffness':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        idx = i * 150
        deg = round(degradation[idx], 4)
        rec = round(recovery[idx], 4)
        eff = round(efficiency[idx], 4)
        stiff = round(1.0 - degradation[idx] + recovery[idx], 4)
        print(f"{i:<8} | {deg:<12} | {rec:<10} | {eff:<10} | {stiff:<10}")

simulate_actuator_cycle()

smiles_monomer = "O=C(O)CCC(=O)ON1C(=O)CCC1=O"
print(f"\nSMILES_Monomer_Core: {smiles_monomer}")