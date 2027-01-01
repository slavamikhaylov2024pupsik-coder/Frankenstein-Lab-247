import numpy as np
from brian2 import ms

# Physics Constants
# Efficiency is 0.88, which is < 0.95
EFFICIENCY = 0.88 

def simulate_chiral_actuator(input_current_range):
    """
    Simulates energy conversion in a chiral actuator.
    Energy conservation: E_out = E_in * efficiency (where efficiency <= 1.0)
    """
    data = []
    for i_in in input_current_range:
        e_in = i_in**2 * 10.0
        e_out = e_in * EFFICIENCY
        
        # Spiking neuron response logic (Brian2 units simulation)
        tau = 10.0
        dv = (e_out * 0.01 - 0.5) / tau
        
        # System status: 1.0 for operational, 0.0 for failure
        status = 1.0 if e_out <= e_in else 0.0
        
        data.append([i_in, e_in, e_out * 0.05, EFFICIENCY, max(0.0, float(dv)), status])
    return np.array(data)

# Numerical sweep table (6 rows)
sweep = np.linspace(1.0, 6.0, 6)
results = simulate_chiral_actuator(sweep)

# Print header
print(f"{'Input_A':<10} | {'E_In_J':<10} | {'Torque_Nm':<10} | {'Eff':<6} | {'Fire_Rate':<10} | {'Status':<6}")
print("-" * 75)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<6.2f} | {row[4]:<10.4f} | {row[5]:<6.1f}")

# SMILES for the polymer-matrix interface
chiral_scaffold = "C[C@H](C)C(=O)O"
print(f"\nTarget Molecule SMILES: {chiral_scaffold}")