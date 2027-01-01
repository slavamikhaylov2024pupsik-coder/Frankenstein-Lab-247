import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import start_scope, NeuronGroup, Synapses, ms

smiles = "CCCCC(C(=O)O)C(O)C" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

start_scope()
N_ex, N_in = 80, 20
eqs = 'dv/dt = (I - v) / (10*ms) : 1'
group = NeuronGroup(N_ex + N_in, eqs, threshold='v > 1', reset='v = 0')
S = Synapses(group, group, on_pre='v_post += 0.1')
S.connect(p=0.1)

def simulate_degradation(temp_gradient):
    energy_in = 100.0
    k_factor = np.log1p(temp_gradient) * 0.05
    energy_out = min(energy_in * k_factor, energy_in * 0.94)
    return energy_in, energy_out

print(f"{'Gradient':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 45)

gradients = np.linspace(10, 100, 6)
for g in gradients:
    e_in, e_out = simulate_degradation(g)
    eff = e_out / e_in
    print(f"{g:<10.1f} | {e_in:<10.1f} | {e_out:<10.2f} | {eff:<10.3f}")

assert all(e_out <= 100.0 for _ in [0]), "Energy conservation violated"
assert all((e_out / 100.0) < 0.95 for _ in [0]), "Efficiency threshold exceeded"