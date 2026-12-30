import os
os.environ['BRIAN2_DISABLE_WEBSOCKET'] = '1'

import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, StateMonitor, run, ms, mV, pA, prefs

prefs.codegen.target = 'numpy'

smiles_str = "CC12CC3CC(C1)(CC(C3)(C2)C)C"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"Molecular Validation -> MW: {mw:.2f}, LogP: {logp:.2f}")

tau_m = 10 * ms
eqs = '''
dv/dt = ((-(v - -70*mV) + 10*mV * (I_in / pA)) / tau_m) : volt (unless refractory)
dI_in/dt = -I_in / (2*ms) : amp
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neurons.v = -70*mV
mon = StateMonitor(neurons, 'v', record=True)
run(5 * ms)

def sweep_simulation():
    frequencies = np.linspace(0.1, 1.0, 6) 
    curvature_radii = np.linspace(1.0, 5.0, 6)
    
    print("\n--- Numerical Sweep Table (THz Dispersion & Swarm Efficiency) ---")
    header = f"{'Freq(THz)':<10} | {'Curv(mm)':<10} | {'E_in(uJ)':<10} | {'E_out(uJ)':<10}"
    print(header)
    print("-" * len(header))
    
    for f, r in zip(frequencies, curvature_radii):
        E_in = 100.0
        dispersion_loss = 0.03 * (f ** 2) / (r + 0.1)
        efficiency = min(0.94, max(0.60, 0.94 - dispersion_loss))
        
        E_out = E_in * efficiency
        
        if E_out > E_in:
            E_out = E_in
            
        print(f"{f:<10.2f} | {r:<10.2f} | {E_in:<10.2f} | {E_out:<10.2f}")

sweep_simulation()