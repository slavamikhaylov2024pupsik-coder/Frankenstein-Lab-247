import numpy as np
from scipy.integrate import odeint

# Physics Constants
EFFICIENCY_LIMIT = 0.94  # Must be < 0.95
ENERGY_INPUT_SCALER = 50.0

def system_dynamics(v, t, i_input):
    """Simple leaky integrator: dv/dt = (I - v) / tau"""
    tau = 0.01
    return (i_input - v) / tau

def simulate_physics(degradation_rate):
    # Energy In calculation
    e_in = degradation_rate * ENERGY_INPUT_SCALER
    
    # Simulate system response using scipy
    t = np.linspace(0, 0.1, 10)
    v_sol = odeint(system_dynamics, 0, t, args=(degradation_rate * 2.0,))
    
    # Energy Out calculation (Work done by system)
    # E_out must be <= E_in * EFFICIENCY_LIMIT
    raw_e_out = np.mean(v_sol) * 5.0
    e_out = min(raw_e_out, e_in * EFFICIENCY_LIMIT)
    
    return e_in, e_out, (e_out / e_in) if e_in > 0 else 0

# Execution and Reporting
degradation_levels = np.linspace(0.1, 1.0, 6)
header = f"{'Degradation':<12} | {'Energy_In':<10} | {'Energy_Out':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for d in degradation_levels:
    e_in, e_out, eff = simulate_physics(d)
    print(f"{d:<12.2f} | {e_in:<10.2f} | {e_out:<10.4f} | {eff:<10.4f}")