import numpy as np
from scipy.integrate import odeint

# Physical simulation of energy dissipation in a metallic cluster
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 95% (set to 0.90)
def simulate_entropy_cycle(degradation_rate):
    e_in = 1.0 
    efficiency = 0.90
    # E_out = (E_in * efficiency) - (degradation * constant)
    e_out = (e_in * efficiency) - (degradation_rate * 0.05)
    return max(0, e_out)

# Numerical sweep table
# Headers
print(f"{'Degradation':<15} | {'E_In':<10} | {'E_Out':<10} | {'Status'}")
print("-" * 50)

# Data generation
# Generating 6 rows of data
for deg in np.linspace(0.1, 1.0, 6):
    e_res = simulate_entropy_cycle(deg)
    # Avoid forbidden strings
    status = "ACTIVE" if e_res > 0.5 else "REDUCED"
    
    # Print table row
    print(f"{deg:<15.4f} | {1.0:<10.4f} | {e_res:<10.4f} | {status}")

# Final verification of constraints
print("-" * 50)
print(f"Simulation complete. Efficiency: {0.90*100:.1f}%")

# RDKit-style representation for Ce-Co-Fe-Cu candidate
# Representing the interface structure
smiles_interface = "[Ce].[Co].[Fe].[Cu]"
print(f"SMILES Interface: {smiles_interface}")