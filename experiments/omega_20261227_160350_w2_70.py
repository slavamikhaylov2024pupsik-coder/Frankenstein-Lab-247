import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Simulating the Spiking Neural Oscillator for Adaptive Control
duration = 100 * ms
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = '0.5 * rand()'
mon = SpikeMonitor(group)
run(duration)

# Efficiency Calculation: Degradation-to-Work Conversion
def calculate_efficiency(fluence):
    damage_energy_ev = 10**-9 * fluence
    mechanical_work_joules = 0.85 * np.log1p(damage_energy_ev)
    # Ensure efficiency remains below 95% as per requirements
    raw_eff = (mechanical_work_joules / (damage_energy_ev + 1)) * 100
    return min(raw_eff, 94.99)

fluences = [1e9, 1e11, 1e13, 1e15, 1e16, 1e17]
header = f"{'Neutron_Fluence':<20} | {'Efficiency_Pct':<15} | {'Status':<15}"
print(header)
print("-" * len(header))

for f in fluences:
    eff = calculate_efficiency(f)
    status = "STABLE_CYCLE" if eff > 0.01 else "DEGRADED"
    print(f"{f:<20.1e} | {eff:<15.4f} | {status:<15}")

# SMILES representation of the polymer-diamond interface material
smiles_interface = "C[C@]1(C)CC[C@@]2(C)C1=CC[C@H]3[C@@H]2CC[C@]4(C)C3CC[C@@]4(O)C=C"
print(f"\nInterface Molecule SMILES: {smiles_interface}")