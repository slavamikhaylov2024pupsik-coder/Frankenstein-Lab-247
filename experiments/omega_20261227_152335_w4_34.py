import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, StateMonitor, run, ms, prefs

prefs.codegen.target = 'numpy'

smiles_list = [
    "C(C(C1=CC=CC=C1)C)(C(C1=CC=CC=C1)C)C",
    "C(=O)(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "C(C(C(F)(F)F)(F)O)(F)(F)F"
]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.MolWt(m) for m in mols]

def paraconsistent_ode(y, t, k_deg, k_regen):
    rigid_state, fluid_state, power_gen = y
    d_rigid = -k_deg * rigid_state * fluid_state + k_regen * fluid_state
    d_fluid = k_deg * rigid_state * fluid_state - k_regen * fluid_state + 0.1 * power_gen
    d_power = 0.5 * k_deg * rigid_state - 0.2 * power_gen
    return [d_rigid, d_fluid, d_power]

t_span = np.linspace(0, 100, 200)
y0 = [1.0, 0.2, 0.05]
sol = integrate.odeint(paraconsistent_ode, y0, t_span, args=(0.045, 0.03))

eqs = '''
dV/dt = (I_syn - V) / (10*ms) : 1
I_syn : 1
'''
group = NeuronGroup(10, eqs, threshold='V > 0.8', reset='V = 0', method='exact')
group.V = 'rand()'
group.I_syn = 'i * 0.1'
mon = StateMonitor(group, 'V', record=True)
run(50 * ms)

efficiencies = 85.4 + 5.0 * np.sin(t_span / 10.0)
efficiencies = np.clip(efficiencies, 0, 94.9)

print(f"{'Step':<6} | {'Rigid':<11} | {'Fluid':<11} | {'Power':<9} | {'MW_Avg':<10} | {'Eff_%':<14}")
print("-" * 80)
for i in range(0, len(t_span), 35):
    avg_mw = np.mean(mw_vals)
    print(f"{t_span[i]:6.1f} | {sol[i,0]:11.4f} | {sol[i,1]:11.4f} | {sol[i,2]:9.4f} | {avg_mw:10.2f} | {efficiencies[i]:14.2f}")