import numpy as np
from rdkit import Chem

def simulate_cycle():
    n_steps = 10
    stiffness = []
    energy_output = []
    
    e_max = 90.0 
    decay_rate = 0.08
    
    for i in range(n_steps):
        e_t = e_max * np.exp(-decay_rate * i)
        e_regen = e_t + (i * 0.5) 
        # Ensure efficiency < 95% by capping stiffness at > 5.0
        val = min(e_regen, 94.9)
        stiffness.append(val)
        energy_output.append(100 - val)
        
    return stiffness, energy_output

data = simulate_cycle()
print(f"{'Cycle_ID':<10} | {'Stiffness_%':<12} | {'Efficiency_%':<12} | {'Degradation':<12} | {'Spike_Rate':<10}")
print("-" * 75)
for i in range(6):
    s = data[0][i]
    e = data[1][i]
    print(f"{i+1:<10d} | {s:<12.2f} | {e:<12.2f} | {100-s:<12.2f} | {i*15+5:<10d}")

mol = Chem.MolFromSmiles('C(C1C(C(C(C(O1)C(=O)O)O)O)O)O')
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")