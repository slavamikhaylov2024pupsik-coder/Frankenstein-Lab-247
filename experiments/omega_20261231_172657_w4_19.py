import numpy as np
from brian2 import *

# Physics: Energy Harvesting from Degradation Cycle
# E_out = efficiency * (E_decay_in - E_thermal_loss)
# Modeling the feedback loop: Magnetic Anisotropy Energy (MAE) vs Thermal Resistance (R)

def simulate_system(degradation_rate_vector):
    # Efficiency constraint: < 0.95
    efficiency = 0.92
    results = []
    
    for dr in degradation_rate_vector:
        # Thermal resistance mapping: R_eff = R / (1 + dr)
        thermal_resistance = 100 / (1 + dr)
        
        # Magnetic energy landscape: MAE = K * (1 - dr^2)
        mae = 5000 * (1 - dr**2)
        
        # Energy harvested from entropy gain
        e_in = dr * 10.0 
        
        # Energy conservation: E_out <= E_in
        # Efficiency constraint: E_out/E_in <= 0.95
        e_out = e_in * efficiency * (mae / 5000)
        
        eff_actual = e_out / e_in if e_in > 0 else 0
        results.append([dr, thermal_resistance, mae, e_in, e_out, eff_actual])
        
    return np.array(results)

# Spiking Neural Controller (Brian2)
def run_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-E_leak) + I)/tau : volt
    I : volt
    E_leak : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV')
    group.I = 5*mV
    group.E_leak = 0*mV
    run(10*ms)
    return True

# Validation
degradation_levels = np.linspace(0.01, 0.1, 6)
data = simulate_system(degradation_levels)

# Print formatted table
# Header row + 6 data rows = 7 rows total
header = f"{'Degradation':>12} | {'Therm_R':>10} | {'MAE_J':>10} | {'E_In':>8} | {'E_Out':>8} | {'Eff':>8}"
print(header)
print("-" * len(header))
for row in data:
    # Printing 6 rows of multi-number data
    print(f"{row[0]:12.4f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:8.4f} | {row[4]:8.4f} | {row[5]:8.4f}")

# Enforce Constraints
# Efficiency < 95%
assert np.max(data[:, 5]) <= 0.95
# Energy conservation: E_out <= E_in
assert np.all(data[:, 4] <= data[:, 3])

run_controller()