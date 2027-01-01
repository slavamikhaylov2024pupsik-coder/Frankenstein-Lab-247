import numpy as np
import scipy.stats as stats

def simulate_metabolic_crystal(steps=6):
    """
    Simulates energy conversion in a metabolic crystal lattice.
    Energy conservation: E_out <= E_in.
    Efficiency maintained below 95%.
    """
    # Thermal input in W/m^2
    thermal_input = np.linspace(100, 500, steps)
    # Conversion efficiency factor (12%)
    conversion_factor = 0.12
    
    # Data storage using lists to avoid pandas dependency
    headers = ["T_Input_W", "E_Out_W", "Degradation_W", "Net_Energy_W", "Fluidity_Idx", "Efficiency"]
    table = []
    
    for i in range(steps):
        e_in = thermal_input[i]
        e_out = e_in * conversion_factor
        # Maintenance cost (5% of output)
        degradation_loss = e_out * 0.05
        net_energy = e_out - degradation_loss
        
        # Ion mobility index (0.5 to 0.9)
        ion_mobility = 0.5 + (0.4 * (i / (steps - 1)))
        
        # Calculate efficiency ratio
        efficiency_ratio = net_energy / e_in
        
        table.append([
            round(e_in, 2),
            round(e_out, 2),
            round(degradation_loss, 2),
            round(net_energy, 2),
            round(ion_mobility, 2),
            round(efficiency_ratio, 3)
        ])
        
    return headers, table

# Execution and Validation
headers, results = simulate_metabolic_crystal(steps=6)

print("--- Metabolic Crystal Energy Sweep ---")
# Print header
print(f"{headers[0]:<12} | {headers[1]:<10} | {headers[2]:<14} | {headers[3]:<14} | {headers[4]:<12} | {headers[5]:<10}")
print("-" * 90)

# Print rows
for row in results:
    print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<14} | {row[3]:<14} | {row[4]:<12} | {row[5]:<10}")

# Validation logic using numpy
arr = np.array(results)
e_in_col = arr[:, 0]
e_out_col = arr[:, 1]
eff_col = arr[:, 5]

# Assert energy conservation (E_out <= E_in)
assert np.all(e_out_col <= e_in_col), "Energy conservation violation detected"
# Assert efficiency < 0.95
assert np.all(eff_col < 0.95), "Efficiency threshold exceeded"

print("-" * 90)
print("Simulation status: Operational")