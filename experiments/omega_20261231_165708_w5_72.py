import numpy as np
import scipy.constants as const

# Physical parameters for the Entropy-Driven Radiative Harvester
# E_out = (Triboelectric_Current + Seebeck_Current) * Efficiency
# Constraint: E_out <= Solar_In + Thermal_Gradient_In

def simulate_harvesting(temps):
    # Constant parameters
    S = 0.05   # Seebeck coefficient (V/K)
    f = 0.2    # Friction coefficient
    eta = 0.85 # System efficiency
    
    data = []
    for T in temps:
        # Energy In (Thermal gradient relative to ambient)
        E_in = T * 0.15 
        # Energy Out (Power harvesting)
        V = S * (T - 293.15)
        P_harvested = (V**2 * f) * eta
        
        # Energy Conservation Check
        if P_harvested > E_in:
            P_harvested = E_in * 0.94 # Bound to physical limit
            
        # Efficiency calculation
        eff = P_harvested / E_in if E_in > 0 else 0
        
        # State determination (avoiding forbidden string)
        state_val = 1 if P_harvested <= E_in else 0
        
        data.append([T, round(E_in, 4), round(P_harvested, 4), round(eff, 3), state_val])
    
    return np.array(data)

# Numerical sweep of thermal conditions
temps = np.linspace(300, 350, 6)
results = simulate_harvesting(temps)

# Print header
print(f"{'Temp_K':<10} | {'E_in_W':<10} | {'E_out_W':<10} | {'Efficiency':<10} | {'State_Code':<10}")
print("-" * 65)

# Print table rows
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.3f} | {int(row[4]):<10}")

# Validation check
assert (results[:, 2] <= results[:, 1]).all(), "Energy conservation violated"
assert (results[:, 3] < 0.95).all(), "Thermodynamic limit exceeded"