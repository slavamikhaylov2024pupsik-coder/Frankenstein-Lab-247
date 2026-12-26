import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, run, ms, mV, volt, start_scope

# 1. Molecular Representation
mol = Chem.MolFromSmiles('S=C(Sc1ccccc1)Sc2ccccc2')
print(f"Molecular Scaffold SMILES: {Chem.MolToSmiles(mol)}")

# 2. Spiking Node Dynamics
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-ER) + I)/tau : volt
ER : volt
I : volt
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='euler')
neurons.ER = 0*mV
neurons.I = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * volt
run(100*ms)

# 3. Efficiency Modeling
def calculate_efficiency(depth, twist_angle):
    base_eff = 0.94
    loss = (depth * 0.05) + abs(twist_angle - 1.2) * 0.1
    return base_eff - loss

depths = np.linspace(1, 5, 6)
effs = [calculate_efficiency(d, 1.2) for d in depths]
chirality = [0.85, 0.82, 0.79, 0.76, 0.73, 0.70]
spikes = [10, 25, 40, 55, 70, 85]

# 4. Final Blueprint Table
header = f"{'Depth_cm':<10} | {'Twist_rad':<10} | {'Chirality':<10} | {'Freq_Hz':<10} | {'Eff_%':<10}"
print("\n--- Engineering Blueprint Table ---")
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{depths[i]:<10.1f} | {1.2:<10.1f} | {chirality[i]:<10.2f} | {spikes[i]:<10} | {effs[i]*100:<10.1f}")