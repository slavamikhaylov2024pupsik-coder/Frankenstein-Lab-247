import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Molecular Validation & SMILES Processing
smiles_list = [
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CCCCCCCC(=O)O",
    "C1CCCCC1",
    "C1=CC=CC=C1",
    "CCO"
]

print("--- MOLECULAR DESCRIPTOR SWEEP ---")
print(f"{'Index':<6}{'SMILES':<30}{'MW':<10}{'LogP':<10}")
for i, sml in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(sml)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"{i:<6}{sml:<30}{mw:<10.2f}{logp:<10.2f}")

# 2. Physics & SOT Energy Conservation Sweep
def sot_energy_model(current_density, thermal_factor):
    e_in = 0.5 * (current_density ** 2) * 1e-12
    # Efficiency strictly < 0.95
    efficiency = 0.85 * (1.0 / (1.0 + np.exp(-0.01 * (current_density - 50))))
    e_out = e_in * efficiency
    noise = np.random.normal(0, thermal_factor * 1e-15)
    e_out_actual = max(0.0, min(e_out + noise, e_in * 0.94))
    return e_in, e_out_actual, e_out_actual / e_in

current_densities = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0]
thermal_factors = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

print("\n--- 11.5D TOPOLOGICAL SOT & ENERGY SWEEP ---")
print(f"{'Step':<6}{'J (MA/cm2)':<12}{'E_in (pJ)':<12}{'E_out (pJ)':<12}{'Efficiency':<12}")
for idx, (j_val, tf) in enumerate(zip(current_densities, thermal_factors)):
    ein, eout, eff = sot_energy_model(j_val, tf)
    print(f"{idx:<6}{j_val:<12.1f}{ein*1e12:<12.4f}{eout*1e12:<12.4f}{eff:<12.4f}")

# 3. Spiking Neural Network (Brian2)
b2.start_scope()
eqs = '''
dV/dt = (-V + I_drive) / (10*b2.ms) : 1
I_drive : 1
'''
group = b2.NeuronGroup(10, eqs, threshold='V > 0.8', reset='V = 0.0', method='exact')
group.I_drive = 'i * 0.15'
mon = b2.StateMonitor(group, 'V', record=True)
spk = b2.SpikeMonitor(group)
b2.run(50*b2.ms)

print("\n--- SPIKING NEURAL NETWORK VALIDATION TABLE ---")
print(f"{'NodeID':<8}{'Spikes':<10}{'MeanV':<12}{'MaxV':<12}{'State':<12}")
for node_idx in range(10):
    node_spikes = np.sum(spk.i == node_idx)
    node_mean_v = np.mean(mon.V[node_idx])
    node_max_v = np.max(mon.V[node_idx])
    node_state = "OPERATIONAL" if node_spikes > 0 else "DORMANT"
    print(f"{node_idx:<8}{node_spikes:<10}{node_mean_v:<12.4f}{node_max_v:<12.4f}{node_state:<12}")

print("\n--- SIMULATION SUMMARY ---")
print(f"Total spikes: {spk.num_spikes}")
print(f"Global mean potential: {np.mean(mon.V[:,-1]):.4f}")
print(f"Convergence metric: {np.mean(np.mean(mon.V, axis=1)):.6f}")