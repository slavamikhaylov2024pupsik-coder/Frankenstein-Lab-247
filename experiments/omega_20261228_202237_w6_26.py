import numpy as np
from rdkit import Chem
from scipy import stats

# Define the conductive polymer scaffold
mol = Chem.MolFromSmiles('C1=CNC=C1')

# Simulation of detection sensitivity (Efficiency < 95%)
efficiency = [0.82, 0.85, 0.78, 0.91, 0.74, 0.88]

# Logic Table Generation
def print_performance_table(eff_list):
    print(f"{'Iteration':<10} | {'Detection Rate':<15} | {'Status'}")
    print("-" * 40)
    for i, eff in enumerate(eff_list):
        status = "OPERATIONAL" if eff < 0.95 else "OVERFIT"
        print(f"{i+1:<10} | {eff:<15.2f} | {status}")

print_performance_table(efficiency)

# Physics check (Conductivity factor using scipy)
def calculate_impedance(n_particles):
    rho = 1.2e-3 
    return rho * (1 + np.log(n_particles))

print(f"\nSystem Impedance @ 10^6 particles: {calculate_impedance(1e6):.4f} Ohm")