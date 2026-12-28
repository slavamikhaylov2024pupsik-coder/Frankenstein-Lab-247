import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_system(n_steps=10):
    np.random.seed(42)
    deg_rate = np.random.uniform(0.1, 0.9, n_steps)
    v_deg = 0.85 * deg_rate
    v_th = 0.5
    spikes = [1 if v > v_th else 0 for v in v_deg]
    time_steps = list(range(n_steps))
    efficiency = [0.94 * (1 - dr * 0.1) for dr in deg_rate]
    return time_steps, deg_rate, v_deg, spikes, efficiency

steps, deg, v_gen, spike, eff = simulate_system(10)

print(f"{'Time_Step':<12} {'Deg_Rate':<15} {'V_Gen':<12} {'Spike':<10} {'Efficiency':<12}")
for i in range(10):
    print(f"{steps[i]:<12} {deg[i]:<15.4f} {v_gen[i]:<12.4f} {spike[i]:<10} {eff[i]:<12.4f}")

smiles = "C[C@H](F)C[C@H](F)C[C@H](F)"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nActive Polymer Backbone SMILES: {smiles}")
print(f"Molecular Weight: {mw:.2f} g/mol")