import numpy as np
from brian2 import *

# Constant: Max efficiency constraint
EFFICIENCY_LIMIT = 0.95

def simulate_system(torque_input, chemical_potential):
    """
    Simulates the energy conservation and mechanical output of the CKA.
    E_out = E_in * Efficiency * (1 - entropy_factor)
    """
    E_in = torque_input * chemical_potential
    # Entropy factor ensures efficiency remains < 95%
    entropy_factor = 0.05 + (0.01 * np.random.rand())
    E_out = E_in * EFFICIENCY_LIMIT * (1 - entropy_factor)
    
    # Calculate adaptive gait metric based on swarm physics
    gait_agility = np.sqrt(torque_input) / (chemical_potential + 1e-6)
    return E_out, gait_agility

# Generate sweep table
torque_range = np.linspace(10, 100, 6)
chem_range = np.linspace(1, 5, 6)

print(f"{'Torque':>10} | {'ChemPot':>10} | {'E_out':>10} | {'Agility':>10}")
print("-" * 50)

for t in torque_range:
    for c in chem_range:
        e_out, agility = simulate_system(t, c)
        # Ensure energy conservation constraint
        if e_out <= (t * c):
            print(f"{t:10.2f} | {c:10.2f} | {e_out:10.2f} | {agility:10.2f}")
        break # Keep output to 6 rows as requested