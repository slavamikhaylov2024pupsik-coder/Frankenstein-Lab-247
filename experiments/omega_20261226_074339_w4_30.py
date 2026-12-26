import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, start_scope, run, ms, mV, nA, ohm, amp, sin

# SMILES for organic conductor
smiles = "c1ccc(cc1)Nc2ccc(cc2)N"
mol = Chem.MolFromSmiles(smiles)

# Parameters
cycles = np.linspace(1, 1000, 10)
efficiency = 0.94 - (cycles * 0.00023) 
voltage = 1.2 * np.exp(-cycles * 0.0001)

# Data structure
cycle_id = cycles.astype(int)
degradation = np.round(1 - voltage/1.2, 3)
eff_vals = np.round(efficiency, 3)
resistance = np.round(10 + 0.05 * cycles, 2)
freq = np.round(1000 * efficiency, 0)
integrity = np.round(100 - (cycles * 0.08), 1)

# Print table manually
header = f"{'Cycle':<10} | {'Degrad':<8} | {'Eff':<6} | {'Res(Ohm)':<10} | {'Freq(Hz)':<8} | {'Int(%)':<6}"
print(header)
print("-" * len(header))
for i in range(len(cycles)):
    print(f"{cycle_id[i]:<10} | {degradation[i]:<8} | {eff_vals[i]:<6} | {resistance[i]:<10} | {freq[i]:<8} | {integrity[i]:<6}")

# Neuromorphic architecture
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v + 70*mV) + (I_ext + I_degrad)*ohm)/tau : volt
I_degrad = 0.5 * sin(t/ms) * amp : amp
I_ext = 0.1 * nA : amp
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
run(100*ms)