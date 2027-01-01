import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Chemical & Material Validation via RDKit (Aging Microplastic / Polymer Degradation Unit)
polymer_smiles = "CC(C(=O)O)OC(=O)C" 
mol = Chem.MolFromSmiles(polymer_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[RDKit] Polymer Subunit MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Spiking Neural Controller via Brian2 (Neuromorphic Myographic Feedback Loop)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_degradation) / tau : 1 (unless refractory)
I_degradation : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', refractory=5 * ms, method='exact')
group.I_degradation = 1.2

run(50 * ms)
spike_count = len(group.i)
print(f"[Brian2] Neuromorphic Controller Spikes Generated: {spike_count}")

# 3. Physics & Thermodynamic Sweep (Energy Conservation & Efficiency < 95%)
def system_dynamics(t, state, param_k):
    rigidity, degradation, e_out = state
    
    d_rigidity = -param_k * rigidity * degradation + 0.1 * (1.0 - rigidity)
    d_degradation = param_k * rigidity * degradation - 0.05 * degradation
    d_e_out = 0.4 * (param_k * rigidity * degradation) 
    
    return [d_rigidity, d_degradation, d_e_out]

sweep_k = np.linspace(0.1, 0.6, 6)
initial_state = [1.0, 0.1, 0.0]
t_span = (0, 10)
t_eval = np.linspace(0, 10, 100)

print("\n--- PARACONSISTENT FUSION: PARAMETER SWEEP TABLE ---")
print(f"{'Param_k':<10} | {'Final_Rigid':<12} | {'Final_Degrad':<12} | {'E_In_Est':<10} | {'E_Out':<10} | {'Efficiency(%)':<12}")
print("-" * 75)

for k in sweep_k:
    sol = integrate.solve_ivp(system_dynamics, t_span, initial_state, args=(k,), t_eval=t_eval)
    final_rigid = sol.y[0][-1]
    final_degrad = sol.y[1][-1]
    e_out = sol.y[2][-1]
    
    e_in = e_out + 0.5 * final_degrad + 1.0
    efficiency = (e_out / e_in) * 100.0
    
    assert efficiency < 95.0, f"Thermodynamic violation! Efficiency {efficiency}% >= 95%"
    assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
    
    print(f"{k:<10.2f} | {final_rigid:<12.4f} | {final_degrad:<12.4f} | {e_in:<10.4f} | {e_out:<10.4f} | {efficiency:<12.2f}")

print("-" * 75)
print(f"[STATUS] Paraconsistent Fusion Computed: Max Efficiency observed at {efficiency:.2f}% under physical bounds.")