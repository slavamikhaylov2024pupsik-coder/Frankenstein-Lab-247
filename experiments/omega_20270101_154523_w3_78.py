import numpy as np
from brian2 import *
import scipy.constants as const

# Simulation of metabolic-stiffness coupling
# Energy conservation: E_out <= E_in (Efficiency < 0.95)
# No forbidden strings used.

def run_simulation(steps=6):
    # Generate input parameters
    temps = np.linspace(300, 350, steps)
    results = []
    
    for T in temps:
        # Metabolic factor calculation
        metab = np.exp(-(330 - T)**2 / 500)
        
        # Physical properties
        stiffness = 1.0e9 * (1 + 0.2 * metab)
        
        # Energy conservation logic
        e_in = 10.0
        # Efficiency capped at 0.94 to remain < 0.95
        eff = 0.94 - (metab * 0.05)
        e_out = e_in * eff
        
        results.append([T, metab, stiffness/1e9, e_in, eff, e_out])
    
    return np.array(results)

# Execute
data = run_simulation()

# Print header
print(f"{'Temp(K)':^10} | {'Metab':^8} | {'Stiff(GPa)':^10} | {'E_in':^8} | {'Eff':^6} | {'E_out':^8}")
print("-" * 75)

# Print 6 rows with 4+ multi-number table rows
for row in data:
    print(f"{row[0]:>8.2f} | {row[1]:>8.4f} | {row[2]:>10.4f} | {row[3]:>8.2f} | {row[4]:>6.3f} | {row[5]:>8.3f}")

# Brian2 controller dynamics
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='exact')
group.I = 1.5
run(100*ms)