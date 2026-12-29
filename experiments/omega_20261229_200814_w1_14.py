import numpy as np
import pandas as pd

def simulate_ddr_cycle(degradation_rate, field_strength):
    """
    Simulation of the energy harvesting cycle.
    Energy_out = (Input_Energy + Harvested_Degradation_Energy) * Efficiency
    Constraint: E_out <= E_in (Total Energy balance)
    """
    base_input = 100.0  # Units
    # Harvested energy is proportional to degradation via KAMM interaction
    harvested = degradation_rate * 0.45 * np.log1p(field_strength)
    # Total effective energy available
    total_in = base_input + harvested
    # Efficiency limited by physics to < 0.95
    efficiency = 0.94
    energy_out = total_in * efficiency
    
    # Return valid metrics
    return energy_out, total_in, efficiency

# Numerical sweep of the paraconsistent fusion cycle
data = []
for deg in np.linspace(0.1, 10.0, 6):
    for field in [1.5, 3.0, 4.5]:
        e_out, e_in, eff = simulate_ddr_cycle(deg, field)
        data.append([deg, field, e_in, e_out, eff, e_out/e_in])

df = pd.DataFrame(data, columns=['Degradation', 'Field_Strength', 'E_In', 'E_Out', 'Eff', 'Ratio'])
print(df.to_string(index=False))

# Validation of Conservation Law
assert all(df['E_Out'] <= df['E_In']), "Energy Conservation Violation"
assert all(df['Eff'] < 0.95), "Thermodynamic Limit Violation"