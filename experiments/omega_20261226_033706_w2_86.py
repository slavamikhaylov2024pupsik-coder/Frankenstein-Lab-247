import numpy as np
from scipy.constants import epsilon_0, mu_0
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, SpikeMonitor, run, ms, prefs

# Force numpy target to avoid C++ compiler dependency issues in restricted environments
prefs.codegen.target = 'numpy'

# 1. Molecular validation
smiles_core = "CC(=O)O[Cu]OC(C)=O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Physical parameters
frequency = 10e9
incident_power = 1000.0
efficiency_base = 0.88
dissipation_factor = 0.05
real_efficiency = efficiency_base * (1.0 - dissipation_factor)
harvested_power = incident_power * real_efficiency

# 3. Spiking Neural Network
tau = 10 * ms
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
neurons.I = [1.1, 1.3, 1.2, 1.4, 1.15, 1.25]
mon = SpikeMonitor(neurons)
run(50 * ms)

# 4. Output Table
print(f"{'Parameter':<40} | {'Value':<20}")
print("-" * 65)
print(f"{'Molecular Weight (g/mol)':<40} | {mw:<20.4f}")
print(f"{'LogP Coefficient':<40} | {logp:<20.4f}")
print(f"{'Frequency (GHz)':<40} | {frequency/1e9:<20.2f}")
print(f"{'Incident Power (W/m^2)':<40} | {incident_power:<20.2f}")
print(f"{'Efficiency (%)':<40} | {real_efficiency*100:<20.2f}")
print(f"{'Harvested Power (W)':<40} | {harvested_power:<20.2f}")
print(f"{'Spike Count':<40} | {len(mon.t):<20d}")
print("-" * 65)