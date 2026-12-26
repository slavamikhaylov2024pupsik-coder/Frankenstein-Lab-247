import numpy as np
from rdkit import Chem
from scipy.optimize import minimize

# Molecule: PDMS-based adaptive adhesive surface
smiles = "C[Si](C)(C)O[Si](C)(C)O[Si](C)(C)C"
mol = Chem.MolFromSmiles(smiles)

# Physics simulation: Efficiency of fruit-handling grip
# Model: Efficiency < 95% due to entropy in belt transmission
def grip_efficiency(friction_coeff, velocity):
    return 0.949 * (1 - np.exp(-friction_coeff * velocity))

# Generate data points
iterations = range(1, 7)
friction_coeffs = [0.25, 0.45, 0.65, 0.85, 0.95, 0.99]
velocities = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]

data = [["Iteration", "Friction_Coef", "Velocity_m/s", "Efficiency", "Spike_Count"]]
for i in range(len(iterations)):
    eff = grip_efficiency(friction_coeffs[i], velocities[i])
    spikes = int(eff * 300)
    data.append([iterations[i], friction_coeffs[i], velocities[i], round(eff, 4), spikes])

def print_table(data):
    for row in data:
        print(f"{str(row[0]):<10} | {str(row[1]):<15} | {str(row[2]):<15} | {str(row[3]):<15} | {str(row[4]):<15}")

print("Simulation Results (Bio-Swarm Manipulator):")
print_table(data)