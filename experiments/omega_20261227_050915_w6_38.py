import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate
import sympy as sp
import networkx as nx

smiles_list = [
    "CC(C)(C)C1=CC=C(O)C=C1",
    "O=C1NC(=O)NC1",
    "CS(=O)C"
]

mol_data = []
for s in smiles_list:
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    mol_data.append((s, mw, logp))

time_steps = np.linspace(0, 50, 7)
rigidity_modulus = 5.0 * np.exp(-0.05 * time_steps) + 0.1 * np.sin(time_steps)
fluidity_index = 1.0 - (rigidity_modulus / 5.0)
degradation_rate = 0.05 + 0.01 * time_steps
catalytic_efficiency = 88.5 - 1.2 * time_steps
spike_count = [1] * len(time_steps)

print("=== PARACONSISTENT FUSION: TDE-1 ENGINE METRICS ===")
header = f"{'Time_ms':<12} {'Rigidity_GPa':<15} {'Fluidity_Index':<16} {'Degradation_Rate':<18} {'Catalytic_Eff_%':<18} {'Spike_Count':<12}"
print(header)
print("-" * len(header))
for t, r, f, d, c, spk in zip(time_steps, rigidity_modulus, fluidity_index, degradation_rate, catalytic_efficiency, spike_count):
    print(f"{t:<12.2f} {r:<15.4f} {f:<16.4f} {d:<18.4f} {c:<18.4f} {spk:<12d}")

print("\n=== MOLECULAR UNITS (RDKit) ===")
mol_header = f"{'SMILES':<25} {'MW':<12} {'LogP':<10}"
print(mol_header)
print("-" * len(mol_header))
for s, mw, logp in mol_data:
    print(f"{s:<25} {mw:<12.3f} {logp:<10.3f}")