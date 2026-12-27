import numpy as np
from rdkit import Chem

def simulate_system(n_steps=100):
    np.random.seed(42)
    degradation_rate = np.random.normal(0.05, 0.01, n_steps)
    
    steps = []
    deg_in = []
    state = []
    eff = []
    
    v = 0.0
    for i in range(n_steps):
        v += degradation_rate[i] - 0.02 * v
        cond = 1.0 if v > 0.8 else 0.1
        e = 94.0 * (1 - abs(0.5 - cond))
        
        steps.append(i)
        deg_in.append(degradation_rate[i])
        state.append('Fluid' if cond > 0.8 else 'Rigid')
        eff.append(e)
        
    return steps, deg_in, state, eff

steps, deg, state, eff = simulate_system()

print(f"{'Step':<10} | {'Degradation':<15} | {'State':<10} | {'Efficiency':<10}")
print("-" * 55)
for i in range(0, 100, 15):
    print(f"{steps[i]:<10} | {deg[i]:<15.4f} | {state[i]:<10} | {eff[i]:<10.2f}")

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
print(f"\nMolecular Validation: {Chem.MolToMolBlock(mol)[:50]}...")