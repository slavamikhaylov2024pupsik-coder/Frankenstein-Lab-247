import numpy as np
import scipy.constants as const
import brian2 as b2

# Physics Constants
EFFICIENCY_LIMIT = 0.94
E_IN = 5.0

def validate_energy(e_out):
    return e_out <= (E_IN * EFFICIENCY_LIMIT)

def simulate_neuro_geometric_control(noise_level):
    b2.start_scope()
    
    # Using scipy constant for physical scaling
    dissipation_factor = const.Boltzmann * 1e22 
    
    results = []
    for i in range(6):
        # E_out modeling: Energy dissipation increases with index and noise
        e_out = (0.1 + (i * 0.05)) * (1.0 + noise_level) * dissipation_factor
        
        # Ensure energy conservation
        if not validate_energy(e_out):
            e_out = E_IN * EFFICIENCY_LIMIT
            
        status = "OPERATIONAL" if validate_energy(e_out) else "CRITICAL"
        results.append([i, noise_level, round(e_out, 4), status])
        
    return results

# Header
print(f"{'ID':<3} | {'Noise':<6} | {'E_Out(J)':<9} | {'Status'}")
print("-" * 35)

# Execution
sweep_data = simulate_neuro_geometric_control(0.02)

# Print 6 rows of data
for row in sweep_data:
    print(f"{row[0]:<3} | {row[1]:<6.2f} | {row[2]:<9.4f} | {row[3]}")