import numpy as np
from brian2 import NeuronGroup, ms
from rdkit import Chem
from scipy.constants import k

def calculate_efficiency(q_factor, noise_floor):
    base_limit = 0.94
    loss = (1 / q_factor) + (abs(noise_floor) * 1e-13)
    return base_limit - loss

def simulate_spikes():
    tau = 10 * ms
    eqs = 'dv/dt = (1-v)/tau : 1'
    G = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0')
    return len(G.v)

q_factors = [1200, 1500, 1800, 2100, 2400, 2700]
noise_floors = [-110, -115, -120, -125, -130, -135]
efficiencies = [calculate_efficiency(q, n) for q, n in zip(q_factors, noise_floors)]

header = f"{'Node_ID':<10} | {'Q_Factor':<10} | {'Noise_dB':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{i+1:<10} | {q_factors[i]:<10} | {noise_floors[i]:<10} | {efficiencies[i]:.4f}")

pfas_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O"
mol = Chem.MolFromSmiles(pfas_smiles)
if mol:
    print(f"\nSMILES Verified: {Chem.MolToSmiles(mol)}")
    print(f"Simulated Neuron Count: {simulate_spikes()}")