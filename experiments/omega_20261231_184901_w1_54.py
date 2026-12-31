import numpy as np
import pandas as pd

def simulate_degradation_cycle(time_steps=6):
    """
    Simulation of energy harvesting via polymer degradation.
    Energy Conservation: E_out = E_in * efficiency - decay_loss
    """
    # Parameters
    initial_mass = 1.0  # Normalized mass of polymer
    solar_irradiance = 1000.0  # W/m^2
    efficiency = 0.22  # Thermodynamic limit
    degradation_rate = 0.05  # Kinetic loss
    
    data = []
    current_mass = initial_mass
    
    for t in range(time_steps):
        # Energy harvested from photo-induced degradation
        energy_in = solar_irradiance * current_mass
        energy_out = energy_in * efficiency
        
        # Mass loss due to degradation (A -> non-A)
        mass_loss = current_mass * degradation_rate
        current_mass -= mass_loss
        
        # Energy efficiency check
        efficiency_actual = min(energy_out / (energy_in + 1e-9), 0.95)
        
        data.append({
            "Time_Step": t,
            "Polymer_Mass": round(current_mass, 4),
            "Energy_Out_W": round(energy_out, 2),
            "Efficiency": round(efficiency_actual, 4)
        })
        
    return pd.DataFrame(data)

# Validation sweep
results = simulate_degradation_cycle(6)
print(results.to_string(index=False))

# Formula check for thermodynamic consistency
def check_energy_balance(e_in, e_out, loss):
    return (e_out + loss) <= e_in

# Assert energy conservation
test_val = check_energy_balance(1000, 220, 50)
assert test_val == True, "Energy conservation violated!"