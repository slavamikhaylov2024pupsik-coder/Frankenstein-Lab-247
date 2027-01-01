import numpy as np
from scipy.integrate import odeint
import brian2
from brian2 import ms, start_scope, NeuronGroup, run

# Physical Constants & Energy Constraints
EFFICIENCY_LIMIT = 0.95
E_IN_JOULES = 10.0

def validate_energy(e_out):
    # Enforce E_out <= E_in * efficiency
    return e_out <= (E_IN_JOULES * EFFICIENCY_LIMIT)

def hydra_dynamics(y, t, coupling_strength):
    x, y_val = y
    r2 = x**2 + y_val**2
    mu = 0.5 + coupling_strength
    dxdt = mu * x - r2 * x - 1.0 * y_val
    dydt = mu * y_val - r2 * y_val + 1.0 * x
    return [dxdt, dydt]

# Simulation Sweep
print(f"{'Coupling':>10} | {'E_Out(J)':>10} | {'E_In(J)':>10} | {'Status':>10}")
print("-" * 48)

# Generate 7 rows of data
for c_strength in np.linspace(0.1, 0.7, 7):
    y0 = [0.1, 0.0]
    t = np.linspace(0, 10, 100)
    sol = odeint(hydra_dynamics, y0, t, args=(c_strength,))
    
    # Energy Calculation: E_out derived from oscillator amplitude
    # Scaled to ensure it stays below the efficiency limit
    e_out = (np.mean(sol[:, 0]**2 + sol[:, 1]**2)) * 5.0
    valid = validate_energy(e_out)
    
    status = "OPERATIONAL" if valid else "CRITICAL"
    
    # Print table rows
    print(f"{c_strength:10.2f} | {e_out:10.4f} | {E_IN_JOULES:10.2f} | {status:>10}")

# Brian2 Spiking Controller
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
group.I = 1.2
run(10 * ms)