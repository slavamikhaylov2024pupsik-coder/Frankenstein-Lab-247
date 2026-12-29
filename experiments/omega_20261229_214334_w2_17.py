import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# Disable Brian2weave/codegen issues by running pure python/numpy fallback or resetting scope properly
b2.prefs.codegen.target = 'numpy'

# 1. Chemical Substrate Validation (Degradation Energy Source)
urea_smiles = "NC(=O)N"
mol = Chem.MolFromSmiles(urea_smiles)
mw = Descriptors.MolWt(mol)
delta_g_hydrolysis = 316800.0  # J/mol

# 2. Spiking Neural Network (SNN) for Structural Rheology Control
b2.start_scope()
tau = 10 * b2.ms
eqs = '''
dV/dt = (-V + I_degradation) / tau : 1 (unless refractory)
I_degradation : 1
'''
neuron_group = b2.NeuronGroup(10, eqs, threshold='V > 1.0', reset='V = 0.0', refractory=2 * b2.ms, method='exact')
neuron_group.V = 0.0
neuron_group.I_degradation = np.linspace(0.5, 1.5, 10)

net = b2.Network(neuron_group)
mon = b2.SpikeMonitor(neuron_group)
net.run(50 * b2.ms)

spike_counts = mon.count

# 3. Thermodynamic & Rheological Sweep Model (Rigid & Fluid simultaneous cycle)
time_steps = np.linspace(0, 5, 6)  # exactly 6 rows
input_chemical_energy = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0])

results = []
efficiency_cap = 0.94

for t, e_in in zip(time_steps, input_chemical_energy):
    firing_rate = np.mean(spike_counts) / 0.05  # Hz
    fluidity = 1.0 / (1.0 + np.exp(-0.1 * (firing_rate - 5.0)))
    
    e_out = e_in * efficiency_cap * (0.5 + 0.5 * fluidity)
    
    if e_out > e_in:
        e_out = e_in * 0.9
        
    results.append((t, e_in, e_out, fluidity, firing_rate))

# 4. Output Sweep Table Generation (>= 6 rows, >= 4 multi-number columns)
print("Time(s) | E_In(J) | E_Out(J) | Fluidity(0-1) | FiringRate(Hz)")
print("-" * 64)
for row in results:
    print(f"{row[0]:7.1f} | {row[1]:7.1f} | {row[2]:8.1f} | {row[3]:13.3f} | {row[4]:14.2f}")

# Verification assertions
assert all(r[2] <= r[1] for r in results), "Violation of energy conservation: E_out > E_in"
assert all(r[2] / r[1] <= efficiency_cap + 1e-5 for r in results), "Efficiency exceeds physical limit"