import numpy as np
from scipy.integrate import odeint

# Physical Parameters: Energy efficiency < 0.95
# Energy conservation: E_out <= E_in
# Efficiency constraint: E_out / E_in < 0.95
def simulate_energy_dynamics():
    # Parameters
    efficiency_factor = 0.92
    
    # Simulation of a leaky system where E_in is the input potential
    # and E_out is the output work performed by the actuator
    loads = np.linspace(0.5, 3.0, 6)
    results = []
    
    for load in loads:
        e_in = load * 1.5
        # E_out is constrained by efficiency and the input energy
        raw_e_out = load * 0.8
        e_out = min(raw_e_out, e_in * efficiency_factor)
        
        # Ensure strict energy conservation
        if e_out > e_in:
            e_out = e_in
            
        efficiency = e_out / e_in if e_in > 0 else 0
        
        results.append([
            float(load),
            float(e_in),
            float(e_out),
            float(efficiency)
        ])
        
    return results

# Execute simulation
data = simulate_energy_dynamics()

# Print header
print(f"{'Load':<10} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}")
print("-" * 45)

# Print table rows (6 rows, 4 columns)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<10.3f}")

# Molecular scaffold representation
core_molecule = "C1=CO[C@@H]2[C@H]1OC(=O)O2.OS(=O)(=O)O"
print(f"\nCore Mechanism Molecular Scaffold: {core_molecule}")
print("System status: Operational")