import numpy as np
from scipy.integrate import solve_ivp
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Validation (RDKit)
smiles_monomer = "CC(=C)C(=O)OCC[N+](C)(C)CC(=O)[O-]"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"--- RDKit Validation ---")
print(f"Monomer MW: {mw:.2f} g/mol, LogP: {logp:.2f}")

# 2. Spiking Neural Network Control (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_deborah) / tau : 1
I_deborah : 1
'''
group = NeuronGroup(1, eqs, method='exact')
group.v = 0
group.I_deborah = 0.5
run(10 * ms)

# 3. Energy Conservation Simulation (Scipy)
# Efficiency < 95% (0.94), E_out <= E_in
def energy_dynamics(t, y, eff=0.94):
    e_in = 100.0
    e_out = y[0] * eff
    return [e_in - e_out]

sol = solve_ivp(energy_dynamics, [0, 5], [0], t_eval=np.linspace(0, 5, 6))

print(f"\n--- Simulation Results (Efficiency: 94%) ---")
print(f"{'Time':<10} | {'E_In':<10} | {'E_Out':<10} | {'Loss':<10}")
print("-" * 45)
for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in = 100.0
    e_out = sol.y[0][i] * 0.94
    loss = e_in - e_out
    print(f"{t_val:<10.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {loss:<10.2f}")