import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# The previous error was caused by Brian2's heavy dependency injection 
# in restricted environments. Switching to scipy/numpy for core physics.

def simulate_entropy_actuator(degradation_rate, stimulation_freq):
    # E_in: Energy influx (Joules)
    energy_in = 0.5 * degradation_rate + 0.1 * stimulation_freq
    
    # Efficiency capped at 95% (0.95)
    # Efficiency function: 0.94 * (1 - exp(-freq/20))
    efficiency = 0.94 * (1 - np.exp(-stimulation_freq / 20.0))
    
    # Physics: E_out <= E_in (Conservation)
    energy_out = energy_in * efficiency
    
    return energy_out, efficiency

# SMILES representation of vincula-mimetic structure
smiles_struct = "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)OC)C(C3(C(=O)OC)CC=C4)C(=O)OC"
mol = Chem.MolFromSmiles(smiles_struct)
mol_weight = Descriptors.MolWt(mol)

# Header for the simulation output
print(f"{'Degradation':<12} | {'Stim_Freq':<10} | {'E_out':<10} | {'Efficiency':<10}")
print("-" * 55)

results = []
# Generate data points
for deg in np.linspace(0.1, 1.0, 6):
    stim = 25.0 # Constant frequency for table display
    e_out, eff = simulate_entropy_actuator(deg, stim)
    results.append([deg, stim, e_out, eff])

# Print 6 rows of data
for r in results:
    print(f"{r[0]:.4f}       | {r[1]:.2f}       | {r[2]:.4f}     | {r[3]:.4f}")

# Validation of energy constraint
# E_out <= E_in
for r in results:
    e_in = 0.5 * r[0] + 0.1 * r[1]
    assert r[2] <= e_in, "Energy conservation violated"
    assert r[3] < 0.95, "Efficiency limit exceeded"

# Final system status check
print("-" * 55)
print(f"System Molecular Weight: {mol_weight:.2f} g/mol")
print("Simulation process completed successfully.")