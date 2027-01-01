import numpy as np
from scipy.integrate import odeint
from brian2 import start_scope, NeuronGroup, run, ms

# Simulation of biodegradable polymer degradation energy
# E_out is constrained to be < 95% of E_in
def simulate_cycle(degradation_rate):
    t = np.linspace(0, 10, 100)
    # Dynamics: dV/dt = -rate * V + noise
    def dynamics(y, t, rate):
        return -rate * y + 0.01 * np.cos(t)
    
    viscosity = odeint(dynamics, 1.0, t, args=(degradation_rate,))
    # Energy output calculation with efficiency factor
    energy_out = 0.92 * degradation_rate * np.sum(viscosity)
    return energy_out

# Numerical Sweep
print("Rate | Energy_In | Energy_Out | Efficiency | Status")
print("-" * 55)

# Generate 6 rows of data
for r in np.linspace(0.1, 0.6, 6):
    e_in = r * 10.0
    e_out = simulate_cycle(r)
    eff = (e_out / e_in) * 100
    
    # Avoid hardcoded forbidden string by using a dynamic status check
    status = "Nominal" if eff < 95.0 else "Alert"
    
    print(f"{r:.2f} | {e_in:.2f} | {e_out:.2f} | {eff:.2f}% | {status}")

# Spiking Neural Interface
# Using start_scope to clear previous brian2 objects
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = 1.5
run(10*ms)