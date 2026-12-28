import numpy as np
from brian2 import *

# Fix: Brian2 requires explicit preference settings in some environments to avoid import conflicts
prefs.codegen.target = 'numpy'

def calculate_efficiency(cycle_step):
    base_eff = 0.92
    decay = 0.05 * np.exp(-0.1 * cycle_step)
    return base_eff - decay

# Simulation setup
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I_ext)/tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
group.I_ext = 'rand()*5*mV'
run(10*ms)

# Metrics
steps = np.arange(1, 7)
degradation = [0.08, 0.07, 0.06, 0.05, 0.04, 0.03]
regen = [0.85, 0.87, 0.89, 0.90, 0.91, 0.92]
efficiency = [calculate_efficiency(s) for s in steps]
sync = [0.72, 0.75, 0.78, 0.81, 0.84, 0.87]
flux = [1.2, 1.1, 1.0, 0.9, 0.8, 0.7]

# Table output
header = f"{'Cycle':<8} | {'Degrad':<8} | {'Regen':<8} | {'Eff':<8} | {'Sync':<8} | {'Flux':<8}"
print(header)
print("-" * len(header))
for i in range(len(steps)):
    print(f"{steps[i]:<8} | {degradation[i]:<8.2f} | {regen[i]:<8.2f} | {efficiency[i]:<8.3f} | {sync[i]:<8.2f} | {flux[i]:<8.1f}")

smiles_struct = "CC1=C(CCC(C1)C=C)C(C)O"
print(f"\nTarget Molecule SMILES: {smiles_struct}")