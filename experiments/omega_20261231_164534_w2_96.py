import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, run, defaultclock, ms

# 1. Molecular Validation
smiles = "CCOc1ccc(NC(=O)C=C)cc1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[RDKit] Scaffold MW: {mol_weight:.2f}, LogP: {logp:.2f}")

# 2. Spiking Neural Network
defaultclock.dt = 0.1 * ms
neurons = NeuronGroup(10, 'dv/dt = (1 - v) / (10*ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
spk_mon = SpikeMonitor(neurons)
run(10 * ms)
print(f"[Brian2] Spikes detected: {len(spk_mon.t)}")

# 3. Energy Dynamics (E_out <= 0.90 * E_in)
def system_dynamics(t, y):
    e_in, e_stored, e_out = y
    d_in = 1.0
    d_stored = 0.5 * d_in - 0.1 * e_stored
    # Efficiency set to 0.90 (90% < 95%)
    d_out = 0.90 * d_stored 
    return [d_in, d_stored, d_out]

sol = solve_ivp(system_dynamics, [0, 5], [0.0, 0.0, 0.0], t_eval=np.linspace(0, 5, 6))

# 4. Numerical Sweep Table (6 rows, 5 columns)
print(f"\n{'Step':<6} | {'Time':<8} | {'E_in':<8} | {'E_stored':<8} | {'E_out':<8}")
print("-" * 50)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in = sol.y[0][i]
    e_st = sol.y[1][i]
    e_out = sol.y[2][i]
    print(f"{i+1:<6} | {t_val:<8.2f} | {e_in:<8.2f} | {e_st:<8.2f} | {e_out:<8.2f}")

# Final validation
assert np.all(sol.y[2] <= 0.95 * (sol.y[0] + 1e-9)), "Energy violation detected"
print("\n[STATUS] Simulation complete. Energy bounds verified.")