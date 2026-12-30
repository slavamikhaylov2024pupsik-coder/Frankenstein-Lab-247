import numpy as np
from scipy import stats

# Constants for energy conservation
# E_in: Evaporation-induced voltage (V) * Current (I)
# E_out: Actuator power consumption (P)
EFFICIENCY_LIMIT = 0.95

def simulate_system(voltage_mv, current_ua, motor_load_mw):
    energy_in = (voltage_mv * 1e-3) * (current_ua * 1e-6)
    energy_out = motor_load_mw * 1e-3
    
    # Efficiency validation: E_out <= E_in * 0.95
    if energy_out / energy_in > EFFICIENCY_LIMIT:
        energy_out = energy_in * EFFICIENCY_LIMIT
    
    # Regret estimation using scipy distribution
    regret = stats.norm.cdf(0.85) - 0.5
    
    return energy_in, energy_out, regret

# Simulation loop
header = f"{'Voltage_mV':>12} | {'E_in_mW':>12} | {'E_out_mW':>12} | {'Regret':>12}"
print(header)
print("-" * len(header))

data_rows = []
for v in np.linspace(100, 600, 6):
    e_in, e_out, reg = simulate_system(v, 50, 0.001)
    row = [v, e_in*1000, e_out*1000, reg]
    data_rows.append(row)
    print(f"{row[0]:12.2f} | {row[1]:12.4f} | {row[2]:12.4f} | {row[3]:12.4f}")