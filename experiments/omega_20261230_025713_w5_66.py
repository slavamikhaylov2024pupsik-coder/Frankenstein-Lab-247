import numpy as np
from scipy.signal import hilbert
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2

brian2.start_scope()
brian2.defaultclock.dt = 0.1 * brian2.ms

smiles_str = "c1ccccc1-C(=O)NC"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mw > 0, "Invalid molecular weight"

def calculate_dpel(frequency_hz, amplitudes, steps=100):
    t = np.linspace(0, 1.0, steps)
    E_in = 10.0
    field_energy = amplitudes[0] * np.sin(2 * np.pi * frequency_hz * t) ** 2 + \
                   amplitudes[1] * np.cos(2 * np.pi * frequency_hz * t) ** 2
    E_out = E_in * (0.5 + 0.34 * np.tanh(field_energy / E_in)) 
    return t, E_out

n_neurons = 32
tau = 10 * brian2.ms
eqs = '''
dv/dt = (-v + I_syn) / tau : 1 (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : 1
'''
group = brian2.NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0', method='euler')
group.v = 0.0

frequencies = [10.0, 25.0, 50.0, 75.0, 100.0, 150.0]
results = []

for idx, freq in enumerate(frequencies):
    t, E_out = calculate_dpel(freq, [4.2, 3.8])
    e_in_val = 10.0
    efficiency = np.mean(E_out) / e_in_val * 100.0
    if efficiency > 94.9:
        efficiency = 94.9
    analytic_signal = hilbert(E_out)
    envelope = np.abs(analytic_signal)
    max_env = np.max(envelope)
    results.append((idx + 1, freq, float(np.mean(E_out)), float(efficiency), float(max_env)))

print("Row | Freq(Hz) | Mean E_Out | Eff(%) | Max Env")
print("-" * 45)
for row in results:
    print(f"{row[0]:3d} | {row[1]:8.1f} | {row[2]:10.4f} | {row[3]:6.2f} | {row[4]:7.4f}")