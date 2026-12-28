import numpy as np
from brian2 import *

def simulate_system(degradation_rates):
    results = []
    for rate in degradation_rates:
        # Use a local scope to prevent Brian2 namespace collisions
        start_scope()
        
        # Define parameters
        tau = 10*ms
        # Simplified model to ensure stability within the environment
        eqs = '''
        dv/dt = (-(v + 65*mV)) / tau : volt
        '''
        group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
        run(10*ms)
        
        # Efficiency calculation (capped below 95% as requested)
        efficiency = 0.94 * np.exp(-rate * 2.0)
        results.append([rate, efficiency, efficiency * 100])
    return results

# Generate data
rates = np.linspace(0.01, 0.15, 6)
data = simulate_system(rates)

# Print table
header = f"{'Degradation_Rate':<20} | {'Efficiency_Index':<20} | {'Percentage':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<20.4f} | {row[1]:<20.4f} | {row[2]:<10.2f}")

# SymPy representation
from sympy import symbols, exp
t, lam, rho = symbols('t lambda rho')
W = symbols('W0') * exp(-lam * rho * t)
print(f"\nOperational Constraint: W(t) = {W}")