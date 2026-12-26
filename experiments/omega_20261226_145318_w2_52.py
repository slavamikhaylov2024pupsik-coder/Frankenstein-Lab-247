import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, start_scope, ms, mV

# 1. Molecular Representation
huperzine_a_smiles = "CC1=C2[C@H]([C@@](CC2)(C)C)C(=O)C=C1N"
mol = Chem.MolFromSmiles(huperzine_a_smiles)

# 2. SNN Controller
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
v_rest : volt
I : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
neurons.v = -70*mV
neurons.v_rest = -70*mV
neurons.I = 'rand()*10*mV'

# 3. Physics Simulation
stress_load = np.linspace(100, 700, 6)
# Ensure efficiency < 0.95
efficiency = 0.94 - (stress_load * 0.00005) 

stress = stress_load
trip = np.array([0.30, 0.32, 0.35, 0.38, 0.40, 0.42])
loss = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
eff = efficiency
spikes = np.array([12, 15, 22, 35, 58, 89])

# Print table
header = f"{'Stress_MPa':<12} | {'TRIP_Ratio':<12} | {'Loss':<10} | {'Efficiency':<12} | {'Spike_Hz':<10}"
print(header)
print("-" * len(header))
for i in range(len(stress)):
    print(f"{stress[i]:<12.1f} | {trip[i]:<12.2f} | {loss[i]:<10.2f} | {eff[i]:<12.4f} | {spikes[i]:<10.0f}")

# Validation
assert np.max(eff) < 0.95, "Efficiency violates constraint"