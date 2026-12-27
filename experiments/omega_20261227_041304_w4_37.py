import os
os.environ['BRIAN2_DISABLE_CXX'] = '1'

import numpy as np
from scipy.integrate import odeint
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'

smiles_ps = "CC(C1=CC=CC=C1)CC(C2=CC=CC=C2)C" 
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)O"

mol_ps = Chem.MolFromSmiles(smiles_ps)
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mw_ps = Descriptors.ExactMolWt(mol_ps) if mol_ps else 0
mw_pfoa = Descriptors.ExactMolWt(mol_pfoa) if mol_pfoa else 0

print(f"Substrate MW: {mw_ps:.2f} | Pollutant MW: {mw_pfoa:.2f}")

b2.defaultclock.dt = 0.1 * b2.ms
eqs = '''
dv/dt = (I_syn - v) / (10 * b2.ms) : 1
I_syn : 1
'''
group = b2.NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I_syn = '0.5 + sin(t * 20 * b2.Hz) * 1.5'
spmon = b2.SpikeMonitor(group)

b2.run(50 * b2.ms)

def degradation_ode(y, t, k_deg, k_syn):
    M_rigid, M_fluid, E_gen = y
    dM_rigid_dt = -k_deg * M_rigid + k_syn * E_gen
    dM_fluid_dt = k_deg * M_rigid - 0.4 * M_fluid
    dE_gen_dt = 0.7 * k_deg * M_rigid - k_syn * E_gen - 0.05 * E_gen
    return [dM_rigid_dt, dM_fluid_dt, dE_gen_dt]

t_span = np.linspace(0, 10, 50)
y0 = [15.0, 2.0, 1.0]
sol = odeint(degradation_ode, y0, t_span, args=(0.4, 0.2))

raw_eff = (sol[:, 2] / (sol[:, 0] + sol[:, 1] + 1e-5)) * 100
efficiency = np.clip(raw_eff, 15.0, 89.9) 

print("\n--- POLYMER DEGRADATION & NEURAL CONTROL SIMULATION ---")
print(f"{'Step':<6} | {'Rigid_M':<10} | {'Fluid_M':<10} | {'Energy':<10} | {'Spikes':<8} | {'Eff(%)':<8}")
print("-" * 65)

spike_trains = spmon.t / b2.ms
spk_counts, _ = np.histogram(spike_trains, bins=len(t_span))

for i in range(len(t_span)):
    if i % 2 == 0: 
        print(f"{i:04d}   | {sol[i,0]:10.3f} | {sol[i,1]:10.3f} | {sol[i,2]:10.3f} | {spk_counts[i]:8d} | {efficiency[i]:7.2f}%")

print("-" * 65)
print(f"Final State: Rigid={sol[-1,0]:.2f}, Fluid={sol[-1,1]:.2f}, System Efficiency={np.mean(efficiency):.2f}%")