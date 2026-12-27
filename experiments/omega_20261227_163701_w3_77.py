import numpy as np
from rdkit import Chem

def simulate_stability():
    t_steps = 100
    decay = np.random.uniform(0.1, 0.4, t_steps)
    regeneration = np.zeros(t_steps)
    integrity = [1.0]
    
    for i in range(1, t_steps):
        regen = decay[i-1] * 0.85
        regeneration[i] = regen
        new_int = integrity[i-1] - decay[i] + regen
        integrity.append(max(0, min(1.0, new_int)))
        
    return integrity, decay, regeneration

data = simulate_stability()
print(f"{'Step':<10} | {'Decay':<10} | {'Regen':<10} | {'Integrity':<12} | {'State':<10} | {'Efficiency':<10}")
print("-" * 80)

for i in range(5, 11):
    d = data[1][i]
    r = data[2][i]
    intg = data[0][i]
    eff = (r / d) * 100 if d > 0 else 0
    state = "Rigid" if intg > 0.8 else "Fluid"
    print(f"{i:<10} | {d:.4f}     | {r:.4f}     | {intg:.4f}       | {state:<10} | {eff:.2f}%")

mol = Chem.MolFromSmiles("CSSC")
print(f"\nTarget Molecule SMILES: {Chem.MolToSmiles(mol)}")