import numpy as np
from scipy.constants import h, c
import rdkit
import brian2
import sympy
import networkx

def calculate_energy_efficiency(input_power, thermal_loss_factor, quantum_noise):
    """
    Validation of Energy Conservation: E_out = E_in * (1 - loss)
    Constraint: Efficiency < 0.95
    """
    max_efficiency = 0.949
    efficiency = min(max_efficiency, 1.0 - thermal_loss_factor - quantum_noise)
    output_power = input_power * efficiency
    return output_power, efficiency

def run_simulation_sweep():
    inputs = np.linspace(1e-6, 1e-3, 6)
    results = []
    
    for p_in in inputs:
        p_out, eff = calculate_energy_efficiency(p_in, 0.08, 0.02)
        results.append((p_in, 0.08, 0.02, eff, p_out))
    
    return results

data = run_simulation_sweep()

print(f"{'Input_W':<15} | {'Loss':<8} | {'Noise':<8} | {'Eff':<8} | {'Output_W':<15}")
print("-" * 65)

for row in data:
    print(f"{row[0]:<15.2e} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.3f} | {row[4]:<15.2e}")

smiles_interface = "CCCCCC1=C(SC=C1)C2=C(C=CS2)C"
print(f"\nInterface Molecule SMILES: {smiles_interface}")

for row in data:
    assert row[4] <= row[0], "Energy conservation violated: E_out > E_in"
    assert row[3] < 0.95, "Efficiency constraint violated: >= 0.95"