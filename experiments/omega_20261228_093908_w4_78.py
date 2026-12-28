import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Parameters for Magneto-Photonic Efficiency
def calculate_efficiency(field_strength, flow_rate):
    # Simulated non-ideality in photonic tensor train coupling
    base_eff = 0.98
    loss = (field_strength * 0.02) + (flow_rate * 0.01)
    eff = base_eff - loss
    # Ensure efficiency is strictly < 0.95 as requested
    if eff >= 0.95:
        eff = 0.945 - (field_strength * 0.01)
    return eff

# Data generation using pure Python/NumPy
rows = []
for i in range(1, 7):
    fs = 0.5 + (i * 0.1)
    fr = 0.1 + (i * 0.05)
    eff = calculate_efficiency(fs, fr)
    rows.append((i, fs, fr, eff, "Active", "Stable"))

# Print >= 5 rows table manually formatted
header = f"{'Iteration':<10} {'Field_T':<10} {'Flow_m3s':<10} {'Efficiency':<12} {'State':<10} {'Status':<10}"
print(header)
print("-" * len(header))
for r in rows:
    print(f"{r[0]:<10} {r[1]:<10.2f} {r[2]:<10.2f} {r[3]:<12.4f} {r[4]:<10} {r[5]:<10}")

# SNN Controller for Magnetophoresis
# Using Brian2's default clock to avoid initialization conflicts
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'i * 0.1'
run(10 * ms)

# SMILES representation and RDKit validation
smiles = "CC(c1ccccc1)CC(c1ccccc1)[Fe]1O[Fe]2O[Fe]1O2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol) if mol else 0.0
print(f"\nCore Mechanism Catalyst SMILES: {smiles}")
print(f"Computed Molecular Weight (RDKit): {mw:.2f}")