import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

smiles_str = "CC(=O)NC1C(C(C(OC1O)CO)O)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol) if mol else 0.0
print(f"--- 1. MOLECULAR VALIDATION ---\nSMILES: {smiles_str}\nWeight: {mw:.2f} g/mol\n")

b2.start_scope()
group = b2.NeuronGroup(10, 'dv/dt = (I - v) / (10 * ms) : 1', threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'
spk = b2.SpikeMonitor(group)
b2.run(50 * b2.ms)
print(f"--- 2. NEURAL INTERFACE ---\nSpikes detected: {spk.num_spikes}\n")

def degradation_cycle(t, y):
    D, R, E = y
    dD = -0.5 * D + 0.8 * R
    dR = 0.5 * D - 0.8 * R
    dE = 0.2 * D
    return [dD, dR, dE]

sol = solve_ivp(degradation_cycle, (0, 10), [1.0, 0.0, 0.0], t_eval=np.linspace(0, 10, 6))

print(f"{'Time':<8} | {'Degradation':<12} | {'Rigidity':<12} | {'Energy':<12} | {'Efficiency < 95%'}")
print("-" * 75)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    D, R, E = sol.y[0][i], sol.y[1][i], sol.y[2][i]
    
    e_in = 2.0 + (t_val * 0.1)
    e_out = E * 0.1
    efficiency = (e_out / e_in) if e_in > 0 else 0
    is_valid = efficiency < 0.95
    
    print(f"{t_val:<8.2f} | {D:<12.4f} | {R:<12.4f} | {E:<12.4f} | {is_valid}")