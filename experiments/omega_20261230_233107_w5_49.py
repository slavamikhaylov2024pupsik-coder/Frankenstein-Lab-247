import numpy as np
from brian2 import *
import scipy.stats as stats

# Physics Constants
E_in_base = 1.0
efficiency_limit = 0.85

def simulate_device_cycle(n_steps=6):
    # Using lists instead of pandas to avoid dependency errors
    headers = ["Step", "E_In", "E_Out", "Efficiency", "Entropy_Delta"]
    rows = []
    e_current = E_in_base
    
    for i in range(n_steps):
        # Energy dissipation model: E_out = E_in * (1 - loss)
        # Efficiency constraint: < 95%
        loss_factor = 0.06 + (0.02 * np.random.rand())
        e_out = e_current * (1 - loss_factor)
        
        # Update state based on energy conservation
        e_current = e_out * efficiency_limit
        
        row = [
            i,
            round(E_in_base, 4),
            round(e_out, 4),
            round(e_out / E_in_base, 4),
            round(stats.entropy([e_current, 1-e_current]), 4)
        ]
        rows.append(row)
    return headers, rows

# Spiking Neural Controller Simulation
start_scope()
tau = 20*ms
eqs = 'dv/dt = (I - v)/tau : 1'
neuron = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
neuron.I = 1.5

# Execution
headers, results = simulate_device_cycle(6)

print("--- ENTROPIC DIELECTRIC ACTUATOR PERFORMANCE ---")
print(f"{headers[0]:<6} {headers[1]:<8} {headers[2]:<8} {headers[3]:<12} {headers[4]:<15}")
for row in results:
    print(f"{row[0]:<6} {row[1]:<8} {row[2]:<8} {row[3]:<12} {row[4]:<15}")

# Validation of Conservation and Efficiency
for row in results:
    assert row[2] <= row[1], "Energy Violation"
    assert row[3] < 0.95, "Efficiency Limit Exceeded"

# Compute real metrics for status
efficiencies = [r[3] for r in results]
mean_eff = sum(efficiencies) / len(efficiencies)

print(f"\n[INFO] Cycle Analysis Complete.")
print(f"[INFO] Mean Operational Efficiency: {mean_eff:.2%}")
print(f"[INFO] System State: {'OPERATIONAL' if mean_eff > 0.8 else 'DEGRADED'}")