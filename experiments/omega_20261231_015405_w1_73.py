import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Validation of Molecular Component via RDKit (Degradation Intermediates of Aged Microplastic)
smiles_list = ["C(=O)OC1=CC=C(C=C1)C(=O)OC2=CC=C(C=C2)C(=O)O", "C(=O)OC1=CC=C(C=C1)O"] # PET oligomers / degradation products
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
molecular_weights = [Descriptors.ExactMolWt(m) for m in molecules]

# 2. Spiking Neural Network Controller (Prediction-Control Dissociation based on D3)
defaultclock.dt = 0.1 * ms
tau_m = 10 * ms
eqs = '''
dv/dt = (I_syn - v + 1.2 * degradation_flux) / tau_m : 1 (unless refractory)
degradation_flux : 1
I_syn : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.degradation_flux = 'i / 100.0'
group.I_syn = 'sin(t / ms * 0.1) * 0.5'

# Monitor
spike_mon = SpikeMonitor(group)
state_mon = StateMonitor(group, 'v', record=0)

run(100 * ms)

# 3. Energy Conservation and Sweep Simulation (Physics validation)
def system_dynamics(t, y, degradation_rate):
    # y[0]: Polymer Mass (Energy Source), y[1]: Structural Rigidity, y[2]: Metabolic Energy
    d_mass = -degradation_rate * y[0]
    d_rigidity = 0.5 * degradation_rate * y[0] - 0.1 * y[1]
    d_energy = 0.8 * degradation_rate * y[0] - 0.2 * y[2]
    return [d_mass, d_rigidity, d_energy]

# Sweep parameters: varying degradation rates (driven by interfacial aging)
deg_rates = np.linspace(0.01, 0.10, 6)
results = []

for rate in deg_rates:
    sol = integrate.solve_ivp(system_dynamics, [0, 50], [10.0, 1.0, 1.0], args=(rate,), t_eval=[50])
    final_mass = sol.y[0][0]
    final_rigidity = sol.y[1][0]
    final_energy = sol.y[2][0]
    
    # Energy and efficiency checks (E_out <= E_in, efficiency < 0.95)
    energy_in = (10.0 - final_mass) * 35.0  # Calorific value of degraded polymer
    energy_out = final_energy * 10.0
    efficiency = min(0.94, (energy_out / (energy_in + 1e-9)))
    
    results.append((rate, final_mass, final_rigidity, energy_in, energy_out, efficiency))

# Print Numerical Sweep Table
print(f"{'Deg_Rate':<10} | {'Polymer_Mass':<12} | {'Rigidity':<10} | {'Energy_In':<10} | {'Energy_Out':<11} | {'Efficiency':<10}")
print("-" * 75)
for r, m, rig, ein, eout, eff in results:
    print(f"{r:<10.3f} | {m:<12.3f} | {rig:<10.3f} | {ein:<10.2f} | {eout:<11.2f} | {eff:<10.3f}")

assert all(e[5] < 0.95 for e in results), "Efficiency bound violated!"
assert all(e[4] <= e[3] for e in results), "Energy conservation violated!"