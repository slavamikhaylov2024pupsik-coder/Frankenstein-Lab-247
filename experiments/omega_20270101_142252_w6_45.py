import numpy as np
import pandas as pd
from brian2 import *

# Constants for the Auto-poietic Cycle
# E_in: Environmental photon flux/stress, E_out: Structural integrity (Modulus)
def structural_integrity(stress, metal_concentration):
    # D2 Insight: Degradation creates reactive sites; Metal concentration restores stiffness
    degradation = 0.5 * stress
    restoration = 1.2 * np.sqrt(metal_concentration)
    integrity = 1.0 - degradation + restoration
    return np.clip(integrity, 0.1, 1.0)

# Simulating the Spiking Neural Control of the Material State
# Neurons represent the density of cross-links
start_scope()
N = 10
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v > 0.8', reset='v = 0')
group.v = 'rand()'
group.I = '0.5 + 0.5 * rand()'

# Sweep Simulation
data = []
stress_levels = np.linspace(0.1, 0.9, 6)
metal_levels = [0.1, 0.2, 0.4, 0.8, 1.5, 2.0]

for s, m in zip(stress_levels, metal_levels):
    integrity = structural_integrity(s, m)
    run(10*ms)
    spikes = len(group.v[group.v > 0.5])
    data.append([s, m, integrity, spikes, integrity * 0.92]) # 0.92 efficiency factor

df = pd.DataFrame(data, columns=['Stress_Input', 'Metal_Conc', 'Integrity', 'Active_Sites', 'Efficiency_Out'])
print(df.to_string(index=False))

# Chemical representation of the cross-linking agent (Example: EDTA-like ligand)
# SMILES: O=C(O)CN(CC(=O)O)CCN(CC(=O)O)CC(=O)O
# Representing the chelation coordination site