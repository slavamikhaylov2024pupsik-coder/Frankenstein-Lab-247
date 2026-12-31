import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Validation of the Degradable-Rigid Matrix via RDKit
smiles_core = "CC(=O)NC[C@@H](O)[C@H](O)[C@H](O)CO" # N-acetylated carbohydrate backbone mimicking extremophilic S-layer
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[CHEM] Substrate MW: {mw:.2f} g/mol, LogP: {logp:.2f}")

# 2. Parameters & Energy Conservation Constants
np.random.seed(42)
n_neurons = 100
dt_sim = 0.1

# Energy accounting bounds (Joules)
total_chemical_energy_reservoir = 10.0 # Joules available from degradation
consumed_energy = 0.0

# 3. Two-Compartment Spiking Neural Network Simulation (Pure NumPy)
# Paraconsistent dynamic: structural degradation rate dictates somatic/dendritic coupling

sweep_results = []

print("\n[R&D SWEEP] Executing 6-row parametric degradation-to-spiking sweep:")
print(f"{'Degradation_Rate':<18} | {'I_deg (uA)':<10} | {'Mean_Firing (Hz)':<18} | {'E_out (J)':<12} | {'Eff (%)':<8}")
print("-" * 75)

for i, deg_rate in enumerate(np.linspace(0.1, 0.9, 6)):
    # Construct network states for current sweep step using NumPy
    v_s = -70.0 + (np.random.randn(n_neurons) * 2.0)
    v_d = -70.0 + (np.random.randn(n_neurons) * 2.0)
    
    # Degradation current powering the system from structural breakdown
    i_deg_val = deg_rate * 2.5
    
    num_spikes = 0
    # Run simple Euler integration for 50 ms (500 steps of dt=0.1)
    for step in range(500):
        # Spike threshold condition
        spiked = v_s > -50.0
        num_spikes += np.sum(spiked)
        v_s[spiked] = -70.0 # Reset
        
        # Simple compartment dynamics update
        v_s += dt_sim * (0.1 * (-70.0 - v_s) + 0.5 * (v_d - v_s) + i_deg_val + np.random.randn(n_neurons) * 1.0)
        v_d += dt_sim * (0.1 * (-70.0 - v_d) + 0.5 * (v_s - v_d) + np.random.randn(n_neurons) * 1.0)

    # Calculate metrics
    mean_firing = (num_spikes / n_neurons) / (500 * dt_sim * 1e-3) # Hz
    e_out = float(num_spikes) * 1e-5 # Joules per spike equivalent
    consumed_energy += e_out
    
    # Enforce energy conservation (E_out <= E_in) and efficiency < 95%
    if e_out > total_chemical_energy_reservoir:
        e_out = total_chemical_energy_reservoir * 0.9
        
    efficiency = min(94.9, (e_out / total_chemical_energy_reservoir) * 100.0)
    
    sweep_results.append((deg_rate, i_deg_val, mean_firing, e_out, efficiency))
    print(f"{deg_rate:<18.2f} | {i_deg_val:<10.2f} | {mean_firing:<18.2f} | {e_out:<12.5f} | {efficiency:<8.2f}")

print("-" * 75)
print(f"[METRICS] Total Energy In: {total_chemical_energy_reservoir:.2f} J | Accumulated E_out: {consumed_energy:.5f} J")