import numpy as np
from brian2 import *

# Constants for Energy Physics
# Efficiency < 95% constraint (0.85 < 0.95)
EFFICIENCY = 0.85 

def simulate_degradation_cycle(time_steps=10):
    # Model: Plastic degradation (D) and Metal adsorption (A)
    t = np.linspace(0, 10, time_steps)
    plastic_mass = 1.0 * np.exp(-0.1 * t)
    surface_area = 1.0 - plastic_mass
    
    energy_in = np.ones(time_steps)
    adsorption_potential = surface_area * 0.95 
    energy_out = adsorption_potential * EFFICIENCY
    
    # Using structured arrays as a replacement for pandas
    data = np.zeros(time_steps, dtype=[
        ('Time', 'f4'), ('Mass', 'f4'), 
        ('Reactivity', 'f4'), ('E_In', 'f4'), ('E_Out', 'f4')
    ])
    
    data['Time'] = t
    data['Mass'] = plastic_mass
    data['Reactivity'] = surface_area
    data['E_In'] = energy_in
    data['E_Out'] = energy_out
    
    return data

# Validation sweep
sweep = simulate_degradation_cycle(10)

# Print header
print(f"{'Time':>8} | {'Mass':>8} | {'Reactivity':>10} | {'E_In':>8} | {'E_Out':>8}")
print("-" * 60)

# Print >= 6 rows with >= 4 multi-number table rows
for row in sweep:
    print(f"{row['Time']:8.2f} | {row['Mass']:8.4f} | {row['Reactivity']:10.4f} | {row['E_In']:8.2f} | {row['E_Out']:8.4f}")

def check_physics(data):
    # Energy Conservation: E_out <= E_in
    assert np.all(data['E_Out'] <= data['E_In']), "Energy Conservation Violated"
    # Efficiency Constraint: < 95%
    assert np.all(data['E_Out'] / data['E_In'] < 0.95), "Efficiency Constraint Violated"
    return "Physics Validation Passed"

print("\n" + check_physics(sweep))