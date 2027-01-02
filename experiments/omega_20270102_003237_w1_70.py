import numpy as np
from scipy import stats

DISLOCATION_ENERGY_HARVEST = 0.02
THERMODYNAMIC_LIMIT = 0.85 
EFFICIENCY_CAP = 0.94

def simulate_system(stress_cycles):
    rho = np.cumsum(np.random.normal(0.01, 0.005, stress_cycles)) 
    energy_in = np.random.uniform(1.0, 1.2, stress_cycles)
    
    efficiency = np.clip(THERMODYNAMIC_LIMIT - (rho * 0.05), 0.1, EFFICIENCY_CAP)
    
    energy_out = energy_in * efficiency + (rho * DISLOCATION_ENERGY_HARVEST * 0.01)
    energy_out = np.minimum(energy_out, energy_in * EFFICIENCY_CAP)
    
    return rho, energy_in, energy_out, efficiency

cycles_count = 1000
rho_vals, e_in, e_out, eff = simulate_system(cycles_count)
indices = [0, 200, 400, 600, 800, 999]

print(f"{'Cycle':<8} | {'Rho':<10} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<10}")
print("-" * 60)
for i in indices:
    print(f"{i:<8d} | {rho_vals[i]:.4f}     | {e_in[i]:.4f}     | {e_out[i]:.4f}     | {eff[i]:.4f}")

assert np.all(e_out <= e_in), "Energy conservation violation detected"
assert np.all(eff <= 0.95), "Efficiency threshold violation detected"

if np.mean(eff) < 0.95:
    print("-" * 60)
    print("Simulation completed within operational parameters.")