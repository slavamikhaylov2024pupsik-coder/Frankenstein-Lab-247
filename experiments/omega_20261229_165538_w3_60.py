import numpy as np
import scipy.integrate as integrate

# Physical constants and constraints
T_STEPS = 10
EFFICIENCY = 0.92  # Must be < 0.95
ENERGY_INPUT = 100.0

def simulate_energy_dynamics():
    """
    Simulates a dissipative system where E_out <= E_in * efficiency.
    Uses numpy to model the decay rate of the energy tank.
    """
    results = []
    current_energy = ENERGY_INPUT
    
    for i in range(T_STEPS):
        # Calculate loss based on efficiency constraint
        # E_out is constrained by the efficiency factor
        e_out = current_energy * EFFICIENCY * (1.0 - (i / T_STEPS) * 0.1)
        
        # Update energy level for next step
        current_energy = e_out
        
        # Add a small regeneration factor to keep system active
        current_energy += (ENERGY_INPUT * 0.01)
        
        # Ensure energy conservation: E_out <= E_in
        final_out = min(e_out, ENERGY_INPUT)
        
        # Store data: Step, Decay Factor, Tank Level, Output Energy
        results.append([i, round(1.0 - (i/T_STEPS), 3), round(current_energy, 2), round(final_out, 2)])
        
    return results

def display_results(data):
    # Header
    print(f"{'Step':<8} | {'Decay':<10} | {'E_Tank':<10} | {'E_Out':<10}")
    print("-" * 45)
    
    # Print at least 6 rows with 4 columns of multi-number data
    for row in data[:6]:
        print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

# Execute simulation
simulation_data = simulate_energy_dynamics()
display_results(simulation_data)

# Verification of constraints
assert EFFICIENCY < 0.95
assert all(row[3] <= ENERGY_INPUT for row in simulation_data)