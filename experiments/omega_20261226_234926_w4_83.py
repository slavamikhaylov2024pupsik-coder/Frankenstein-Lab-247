import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import os
os.environ['BRIAN_SETUP_NO_TEST_CXX'] = '1'
import brian2

brian2.prefs.codegen.target = 'numpy'
from brian2 import *

smiles_list = [
    "CC(C(=O)O)CC(C(=O)O)C",
    "C1=CC(=C(C=C1O)O)O",
    "C(F)(F)(F)C(F)(F)C(=O)O"
]

print("--- RDKit Molecular Properties ---")
for i, s in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"Molecule {i+1}: MW = {mw:.2f}, LogP = {logp:.2f}")

defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_input) / tau) : 1 (unless refractory)
I_input : 1
'''
np.random.seed(42)
P = NeuronGroup(6, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=5*ms, method='exact')
P.v = np.random.rand(6) * 0.5
P.I_input = np.array([0.5, 1.2, 2.1, 0.8, 1.9, 2.5])

monitor = SpikeMonitor(P)
run(100 * ms)

print("\n--- SNN Active Inference Spike Counts ---")
spike_counts = monitor.count
for idx, count in enumerate(spike_counts):
    print(f"Neuron {idx}: {count} spikes (Input current: {P.I_input[idx]})")

def degradation_kinetics(y, t, k_base, efficiency_factor):
    toxin, sites = y
    d_toxin = -k_base * toxin * sites * efficiency_factor
    d_sites = -0.05 * sites + 0.01 * toxin
    return [d_toxin, d_sites]

t_span = np.linspace(0, 24, 100)
y0 = [100.0, 50.0]
solution = integrate.odeint(degradation_kinetics, y0, t_span, args=(0.002, 0.894))

print("\n--- Degradation Kinetics Validation Table (Eff < 95%) ---")
print("Time (h) | Toxin Concentration (mg/L) | Active Sites")
print("-----------------------------------------------------")
for i in range(0, len(t_span), 15):
    print(f"{t_span[i]:8.1f} | {solution[i,0]:26.2f} | {solution[i,1]:12.2f}")
print(f"{t_span[-1]:8.1f} | {solution[-1,0]:26.2f} | {solution[-1,1]:12.2f}")