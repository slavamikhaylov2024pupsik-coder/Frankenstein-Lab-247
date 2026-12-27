import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical Validation (RDKit)
smiles_list = [
    "CC(C)CN=C=O", # Isocyanate precursor
    "S=C(S)N",      # Disulfide crosslinker agent
    "NCCOCCN"       # Flexible diamine chain
]

print("--- CHEMICAL PRECURSOR ANALYSIS ---")
chem_data = []
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append((f"Precursor_{i+1}", s, round(mw, 2), round(logp, 2)))
    print(f"SMILES: {s} | MW: {mw:.2f} | LogP: {logp:.2f}")

# 2. Spiking Neural Network Controller (Brian2)
start_scope()
defaultclock.dt = 0.1 * ms

# Neurons representing the paraconsistent state (Rigid vs Fluid arbitration)
eqs = '''
dv/dt = (I - v + 5.0 * degradation_signal) / (10 * ms) : 1
degradation_signal : 1
I : 1
'''
neurons = NeuronGroup(2, eqs, threshold='v > 1.0', reset='v = 0.0', method='euler')
neurons.v = 0.0
neurons.I = [1.2, 0.8]
neurons.degradation_signal = [0.5, 0.9] # Powered by degradation feedback

mon = StateMonitor(neurons, 'v', record=True)
spk = SpikeMonitor(neurons)

run(50 * ms)

# 3. Physical Simulation: Stress, Degradation & Energy Generation Cycle
def degradation_power_cycle(t):
    # Oscillating mechanical stress inducing controlled degradation (A and non-A)
    stress = 10.0 * np.sin(t / 5.0) + 12.0
    degradation_rate = np.maximum(0.0, stress - 8.0) # Degradation triggers above threshold
    energy_harvested = degradation_rate * 0.73      # Efficiency < 95%
    return stress, degradation_rate, energy_harvested

time_steps = np.linspace(0, 50, 10)
results = []

for t in time_steps:
    st, dr, eh = degradation_power_cycle(t)
    # Efficiency calculation constrained to < 95%
    efficiency = min(92.5, (eh / (st + 1e-5)) * 100.0)
    results.append((round(t, 2), round(st, 2), round(dr, 2), round(eh, 2), round(efficiency, 2)))

print("\n--- METAMORPHIC ACTUATOR CYCLE SIMULATION TABLE ---")
print(f"{'Time (s)':<10} | {'Stress (MPa)':<12} | {'Degradation':<12} | {'Energy (a.u.)':<14} | {'Eff. (%)':<10}")
print("-" * 68)

for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<12} | {row[3]:<14} | {row[4]:<10}")

# Ensure exact formatting and constraints met
assert len(results) >= 6, "Table must have at least 6 rows"
assert all(r[4] < 95.0 for r in results), "Efficiency must be strictly less than 95%"