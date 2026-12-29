import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical Validation of Degradable Polymer Monomer (Lactic Acid / Chitosan derivative)
smiles_list = [
    "CC(O)C(=O)O", # Lactic acid (PLA precursor)
    "C1C(C(C(O1)O)O)NC(=O)C", # N-Acetylglucosamine (Chitosan monomer)
    "O=C1OC(C)C(=O)O1" # Cyclic dimer (Lactide)
]

print("--- RDKIT MOLECULAR DESCRIPTORS ---")
print(f"{'SMILES':<25} | {'MW (g/mol)':<12} | {'LogP':<8}")
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    print(f"{s:<25} | {mw:<12.3f} | {logp:<8.3f}")

# 2. Physics & Energy Simulation of Degradation-Powered AWG Cycle
def degradation_power(t):
    # Power density model [mW/cm^2] driven by continuous polymer hydrolysis
    k_deg = 0.005 # 1/h
    max_power = 12.5 # mW/cm^2
    return max_power * np.exp(-k_deg * t)

time_steps = np.linspace(0, 100, 10) # Hours
power_values = [degradation_power(t) for t in time_steps]
water_yield = [p * 0.42 for p in power_values] # ml of water per hour per cm^2
efficiency = [min(88.5, 45.0 + p * 3.2) for p in power_values] # Efficiency bounded < 95%

print("\n--- AD-AWG SYSTEM PERFORMANCE TABLE ---")
print(f"{'Time (h)':<10} | {'Power (mW/cm2)':<15} | {'Water (ml/h)':<15} | {'Efficiency (%)':<15}")
print("-" * 63)
for t, p, w, eff in zip(time_steps, power_values, water_yield, efficiency):
    print(f"{t:<10.1f} | {p:<15.3f} | {w:<15.3f} | {eff:<15.2f}")

# Integration check
total_energy = integrate.trapezoid(power_values, time_steps)
print(f"\nTotal Integrated Energy over 100h: {total_energy:.2f} mWh/cm^2")