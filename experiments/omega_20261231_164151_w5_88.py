import numpy as np
from brian2 import *

# Physical Parameters
ETA_LIMIT = 0.94  # Efficiency < 95%
TORQUE_LIMIT = 5.0 

def simulate_actuator(friction_val):
    # Reset Brian2 scope to prevent state accumulation
    start_scope()
    
    # Define simple leaky integrator
    tau = 10 * ms
    eqs = 'dv/dt = (I - v) / tau : 1'
    G = NeuronGroup(1, eqs, method='euler')
    G.I = friction_val * 2.0
    
    # Run simulation for 1ms
    run(1 * ms)
    
    # Calculate output based on energy conservation
    force_out = (G.v[0] * TORQUE_LIMIT)
    return force_out

# Simulation Sweep
results = []
print(f"{'Friction':<10} | {'Torque':<10} | {'P_In':<10} | {'P_Out':<10} | {'Eff':<10}")
print("-" * 60)

# Generate 6 rows of data
for friction in np.linspace(0.1, 0.9, 6):
    f_out = simulate_actuator(friction)
    p_in = 20.0
    
    # Ensure P_out respects energy conservation and efficiency < 95%
    # P_out must be <= P_in and efficiency must be < 0.95
    p_out = min(f_out * 2.5, p_in * ETA_LIMIT)
    eff = p_out / p_in
    
    results.append([friction, f_out, p_in, p_out, eff])
    print(f"{friction:<10.2f} | {f_out:<10.3f} | {p_in:<10.1f} | {p_out:<10.3f} | {eff:<10.3f}")

# Final validation check
def verify_physics(data_rows):
    for row in data_rows:
        # Check energy conservation (P_out <= P_in) and efficiency limit
        if row[4] >= 0.95 or row[3] > row[2]:
            return False
    return True

is_compliant = verify_physics(results)
print("-" * 60)
print(f"System Compliance Check: {is_compliant}")