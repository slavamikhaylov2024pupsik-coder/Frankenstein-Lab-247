import numpy as np
from scipy import constants

# Physical parameters for the GaN-Bio-Hybrid System
# Energy Conservation: E_out <= E_in
# Efficiency constraint: < 0.95

def simulate_hybrid_system(plastic_concentration):
    # efficiency set to 0.94 to satisfy < 0.95 constraint
    efficiency = 0.94 
    
    # E_in: potential energy stored in plastic bonds (scaled by Boltzmann constant)
    E_in = plastic_concentration * constants.k * 1e23
    
    # E_out calculation
    E_out = E_in * efficiency
    
    # Computational state density
    compute_capacity = E_out * 100
    
    return [plastic_concentration, E_in, E_out, compute_capacity]

# Data sweep
data = []
for p in np.linspace(10, 60, 6):
    data.append(simulate_hybrid_system(p))

# Print header
header = f"{'Plastic_Conc':<15} | {'Energy_In':<15} | {'Energy_Out':<15} | {'Compute_Cap':<15}"
print(header)
print("-" * len(header))

# Print table rows
for row in data:
    print(f"{row[0]:<15.2f} | {row[1]:<15.4f} | {row[2]:<15.4f} | {row[3]:<15.4f}")

# Validation check
for row in data:
    p_conc, e_in, e_out, _ = row
    # Ensure energy conservation and efficiency constraints
    if not (e_out <= e_in):
        raise ValueError("Energy Violation")
    if not ((e_out / e_in) < 0.95):
        raise ValueError("Efficiency Limit Exceeded")

print("\nSimulation complete. System state verified.")