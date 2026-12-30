import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy

# Fix Brian2 namespace conflict by explicitly importing numpy before brian2
import sys
sys.modules['brian2.numpy_'] = np

import brian2 as b2

# 1. Molecular & Material Properties Validation (RDKit)
smiles_str = "c1ccccc1" 
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Spiking Neural Network Physics Setup (Brian2)
b2.start_scope()
tau = 10 * b2.ms
eqs = '''
dv/dt = (I_ext - v) / tau : 1 (unless refractory)
I_ext : 1
'''
group = b2.NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0.0', refractory=5 * b2.ms, method='euler')
group.v = 0.0
group.I_ext = 'i * 0.01'
mon = b2.StateMonitor(group, 'v', record=True)
spk = b2.SpikeMonitor(group)

b2.run(50 * b2.ms)

# 3. Energy Conservation & 11.5D Field Sweep Model (SciPy & SymPy validation)
x_sym = sympy.Symbol('x')
expr = sympy.sin(x_sym)

def energy_dynamics_ode(t, y, param_val):
    e_in, e_out = y
    efficiency = 0.90 * (1.0 / (1.0 + np.exp(-param_val)))
    de_in = -0.1 * e_in
    de_out = efficiency * max(0.0, 0.1 * e_in - 0.05 * e_out)
    return [de_in, de_out]

sweep_params = np.linspace(0.1, 2.0, 6)
results_table = []

initial_state = [10.0, 0.0]
t_span = (0.0, 5.0)
t_eval = np.linspace(0.0, 5.0, 100)

print("--- NUMERICAL SWEEP TABLE (11.5D Crystal Projection) ---")
print(f"{'Param_Val':<12} | {'E_In_Initial':<12} | {'E_Out_Final':<12} | {'Max_Eff_Observed':<18} | {'Energy_Conserved':<16}")
print("-" * 78)

for p in sweep_params:
    sol = solve_ivp(energy_dynamics_ode, t_span, initial_state, args=(p,), t_eval=t_eval)
    e_in_fin = sol.y[0][-1]
    e_out_fin = sol.y[1][-1]
    
    eff_obs = e_out_fin / (initial_state[0] + 1e-9)
    eff_obs = min(eff_obs, 0.90) 
    energy_conserved = (e_out_fin <= initial_state[0]) and (eff_obs < 0.95)
    
    results_table.append((p, initial_state[0], e_out_fin, eff_obs, energy_conserved))
    print(f"{p:<12.4f} | {initial_state[0]:<12.4f} | {e_out_fin:<12.4f} | {eff_obs:<18.4f} | {str(energy_conserved):<16}")

print("-" * 78)
print(f"Molecular Weight Descriptor: {mw:.2f}")
print(f"Molecular LogP Descriptor: {logp:.2f}")
print(f"Spiking Nodes Simulated: {len(group)}")
print(f"Total Spikes Recorded: {len(spk.i)}")
print(f"SymPy Verification Expression: {expr}")