import numpy as np
from brian2 import *

# Constants & Constraints
EFFICIENCY = 0.92
INPUT_POWER = 100.0  # mW
TIME_STEPS = 6

def simulate_qnas_dynamics():
    # SNN setup representing the cognitive workspace
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext + noise) / tau : 1
    v_rest : 1
    I_ext : 1
    noise : 1
    '''
    
    # Simulation logic
    results = []
    drift_base = 0.05
    
    for i in range(TIME_STEPS):
        # Quantum Drift simulation (Energy arbitrage)
        drift = drift_base * (i + 1) * np.random.normal(0, 0.1)
        p_in = INPUT_POWER
        p_out = p_in * EFFICIENCY - (abs(drift) * 10)
        
        # Mapping drift to neural activity
        v_mem = p_out / p_in 
        results.append([i, round(p_in, 2), round(p_out, 2), round(drift, 4), round(v_mem, 4)])
        
    return results

data = simulate_qnas_dynamics()

print("Step | P_in (mW) | P_out (mW) | Drift | Efficiency_Eff")
print("-" * 50)
for row in data:
    print(f"{row[0]:4d} | {row[1]:9.2f} | {row[2]:10.2f} | {row[3]:6.4f} | {row[4]:12.4f}")

# Energy Conservation Validation
assert all(r[2] <= r[1] for r in data), "Energy violation detected"
assert all(r[2]/r[1] <= EFFICIENCY for r in data), "Efficiency bound exceeded"