import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_core = "CN1C2CC3CC(C2)C1C(OC(=O)C(CO)C6=CC=CC=C6)C3"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def onsager_transport_simulation(applied_potential_mV, pore_radius_nm):
    L11 = 1.2e-12 * (pore_radius_nm ** 2)
    L12 = 0.4e-12 * applied_potential_mV
    L22 = 8.5e-10
    
    flux_mole_sec = L11 * applied_potential_mV + L12 * 0.1
    current_A = L12 * applied_potential_mV + L22 * 0.1
    
    efficiency_pct = 92.5 - (1.0 / pore_radius_nm) * 3.2
    return flux_mole_sec, current_A, min(efficiency_pct, 94.9)

def neuron_model(v, t, I):
    return (-v + I) / 10.0

t = np.linspace(0, 50.5, 505)
spike_count = 0
for i in range(100):
    I_val = i * 0.01
    sol = odeint(neuron_model, 0.0, t, args=(I_val,))
    spikes = np.sum(sol > 1.0)
    if spikes > 0:
        spike_count += 1

potentials = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
results = []
for p in potentials:
    f, c, eff = onsager_transport_simulation(p, 2.5)
    results.append((p, f, c, eff))

print("--- OITMM MULTIVERSE ARBITRAGE SIMULATION REPORT ---")
print(f"Core Molecule SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} | LogP: {logp:.2f} | Active Neurons: {spike_count}")
print("-" * 75)
print(f"{'Potential (mV)':<15} | {'Flux (mol/s)':<18} | {'Current (A)':<15} | {'Efficiency (%)':<15}")
print("-" * 75)
for r in results:
    print(f"{r[0]:<15.1f} | {r[1]:<18.3e} | {r[2]:<15.3e} | {r[3]:<15.2f}")
print("-" * 75)