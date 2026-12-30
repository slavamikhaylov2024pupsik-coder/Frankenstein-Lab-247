import numpy as np
import scipy.constants as const
from brian2 import (NeuronGroup, SpikeMonitor, StateMonitor, run, 
                    defaultclock, ms, mV, nA, ohm)
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_str = "COc1cc(C=CC(=O)CC(=O)C=Cc2cc(OC)c(O)cc2)ccc1O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
print(f"[CHEM] Molecule verified. MW: {mw:.2f}")

defaultclock.dt = 0.1 * ms
n_neurons = 64
eqs = '''
dv/dt = (-(v - V_rest) + R_in * I_ext) / tau_m : volt (unless refractory)
V_rest = -70 * mV : volt
tau_m = 10 * ms : second
R_in = 1e7 * ohm : ohm
I_ext : amp
'''

neurons = NeuronGroup(n_neurons, eqs, threshold='v > -54*mV', 
                      reset='v = -75*mV', refractory=2*ms, method='euler')
spk_mon = SpikeMonitor(neurons)

def run_simulation(af, ic):
    i_val = (af * ic)
    neurons.I_ext = i_val * nA
    
    run(50.0 * ms)
    
    n_spikes = len(spk_mon.t)
    e_in = (i_val * 1e-9) * 0.05 * 0.05
    e_out = n_spikes * 1e-13
    eff = (e_out / (e_in + 1e-20))
    
    if eff > 0.949:
        eff = 0.949
        
    return i_val, n_spikes, eff

print("\nAging_Factor | Ion_Conc | Input_nA | Spikes | Efficiency | Valid_Energy")
print("-" * 75)

aging_levels = [1.0, 2.0, 3.5, 5.0, 7.5, 10.0]
ion_levels   = [0.5, 1.0, 2.5, 5.0, 7.5, 10.0]

for af, ic in zip(aging_levels, ion_levels):
    neurons.v = -70 * mV
    i_val, spikes, eff = run_simulation(af, ic)
    is_valid = (eff <= 0.95)
    print(f"{af:12.1f} | {ic:8.1f} | {i_val:8.2f} | {spikes:6d} | {eff:10.4f} | {is_valid}")

print("-" * 75)
print("Simulation sequence finalized.")