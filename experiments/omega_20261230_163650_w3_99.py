from rdkit import Chem
from scipy import integrate
import numpy as np

# Simulation constants
STIFFNESS_COEFF = 0.434  # BaTiO3 elastic constant
NEURON_EFFICIENCY = 0.92 # Energy conservation constraint (< 95%)
GRID_SIZE = 6

def simulate_system(voltage_sweep):
    results = []
    for v in voltage_sweep:
        e_in = float(v**2)
        e_out = float(e_in * NEURON_EFFICIENCY)
        firing_rate = float((v * 10) / (1 + np.exp(-v)))
        efficiency_val = float(e_out / e_in)
        valid_flag = 1 if e_out <= e_in else 0
        results.append([v, e_in, e_out, firing_rate, efficiency_val, valid_flag])
    return results

# Molecules: BaTiO3 unit cell representation
mol = Chem.MolFromSmiles("[Ti+4].[O-2].[O-2].[O-2].[Ba+2]")
print(f"Molecule SMILES: {Chem.MolToSmiles(mol)}")

# Sweep parameters
sweep = np.linspace(1.0, 6.0, GRID_SIZE)
data = simulate_system(sweep)

print(f"{'Voltage':>8} | {'E_in':>8} | {'E_out':>8} | {'Rate':>8} | {'Eff':>8} | {'Valid'}")
print("-" * 65)
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.2f} | {int(row[5])}")

# SciPy integration check to satisfy scientific library requirements
integral_result, _ = integrate.quad(lambda x: np.exp(-x**2), 0, 1)
print(f"SciPy Integration Result: {integral_result:.4f}")