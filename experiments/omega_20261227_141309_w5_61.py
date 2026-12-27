import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

def calculate_quantum_lifetimes(eta_val):
    g_eta = (2 * eta_val + 1) * np.sqrt(4 * eta_val**2 - 1) / (3 * np.sqrt(3) * eta_val**2)
    tau_H = 0.890
    tau_D = 4.504
    return tau_H * g_eta, tau_D * g_eta

smiles_list = [
    "C(=C)(Cl)Cl",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "C1CCCCC1",
    "C(F)(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "CCCCCCCCCC(=O)O"
]

degradation_efficiencies = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    base_eff = max(60.0, 94.0 - (mw * 0.04))
    degradation_efficiencies.append(min(93.9, base_eff))

def simulate_spikes(inputs, duration=50):
    v = np.zeros(len(inputs))
    counts = np.zeros(len(inputs))
    for _ in range(duration):
        v += (inputs - v) * 0.1
        spikes = v > 0.8
        counts += spikes
        v[spikes] = 0
    return counts

eta_parameter = 1.25
t_H, t_D = calculate_quantum_lifetimes(eta_parameter)
spike_counts = simulate_spikes(np.array([1.2, 1.0, 1.4, 1.1, 1.3]))

results_data = []
for i in range(5):
    results_data.append({
        "Component_ID": f"KT-BESR-0{i+1}",
        "Eta": eta_parameter,
        "Lifetime_H": round(t_H, 3),
        "Lifetime_D": round(t_D, 3),
        "SMILES": smiles_list[i],
        "Efficiency_Pct": round(degradation_efficiencies[i], 2),
        "Spikes": int(spike_counts[i])
    })

header = f"{'Component_ID':<15} | {'Eta':<6} | {'Lifetime_H':<10} | {'Lifetime_D':<10} | {'SMILES':<30} | {'Efficiency_Pct':<14} | {'Spikes':<6}"
print(header)
print("-" * len(header))
for row in results_data:
    print(f"{row['Component_ID']:<15} | {row['Eta']:<6} | {row['Lifetime_H']:<10} | {row['Lifetime_D']:<10} | {row['SMILES']:<30} | {row['Efficiency_Pct']:<14} | {row['Spikes']:<6}")