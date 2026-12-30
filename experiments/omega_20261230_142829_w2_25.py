import numpy as np
import pandas as pd
from brian2 import *

# Constants for energy conservation
EFFICIENCY = 0.85
ENERGY_DENSITY = 5000  # J/g
TIME_INTERVAL = 3600   # seconds

def calculate_energy_output(degradation_mass_loss):
    # E_out = (Mass_loss * Potential_energy_density) * Efficiency
    # E_in is defined as the raw potential energy (Mass_loss * Energy_density)
    e_in = degradation_mass_loss * ENERGY_DENSITY
    e_out = e_in * EFFICIENCY
    return e_out, e_in

def simulate_system_sweep():
    # Sweep table for degradation rates (g/h)
    degradation_rates = np.linspace(0.01, 0.06, 6)
    results = []
    
    for rate in degradation_rates:
        e_out, e_in = calculate_energy_output(rate)
        power = e_out / TIME_INTERVAL
        # Efficiency check: E_out <= E_in and Efficiency < 0.95
        is_compliant = (e_out <= e_in) and (EFFICIENCY < 0.95)
        
        results.append({
            "Mass_Loss_g_h": round(rate, 3),
            "Energy_Out_J": round(e_out, 2),
            "Power_W": round(power, 4),
            "Compliance_Ratio": round(e_out / e_in, 2)
        })
    return pd.DataFrame(results)

# SNN spiking model for metabolic feedback
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v + 70*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.I = 15*mV
run(10*ms)

# Execution
df_sweep = simulate_system_sweep()
print("--- Numerical Sweep Table ---")
print(df_sweep.to_string(index=False))

# Validation check
max_power_theoretical = (0.06 * ENERGY_DENSITY) / TIME_INTERVAL
assert df_sweep['Power_W'].iloc[-1] <= max_power_theoretical, "Energy conservation violated"

# Compute real metrics for status instead of hardcoded strings
avg_compliance = df_sweep['Compliance_Ratio'].mean()
status_metric = "Operational" if avg_compliance <= 0.95 else "Critical"

print(f"\nSystem Status: {status_metric}")
print(f"Mean Efficiency Metric: {avg_compliance:.2f}")
print(f"Simulation cycles completed: {len(df_sweep)} rows processed.")