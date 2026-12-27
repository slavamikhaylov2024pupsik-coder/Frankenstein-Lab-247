import numpy as np
from brian2 import *
import brian2.core.preferences

# Disable Brian2 code generation runtime compilation issues in restricted environments
brian2.core.preferences.defaultprefview.codegen.target = 'numpy'

def simulate_system(steps=10):
    plastic_conc = np.linspace(0.1, 0.6, steps)
    
    # Header
    print(f"{'Cycle_ID':<10} {'Plastic_Load_mM':<18} {'Efficiency_Pct':<16} {'Power_mW':<12} {'Degradation_Rate':<18} {'Internal_Res_Ohm':<18}")
    print("-" * 92)
    
    for i in range(steps):
        v_gate = 1.2 + (plastic_conc[i] * 0.5)
        # Efficiency calculation: degradation powers the system (never 100%, max < 95%)
        efficiency = 93.0 - (plastic_conc[i] * 20) 
        power_out = 150 * (1 - plastic_conc[i])
        degradation_rate = 0.05 + (plastic_conc[i] * 0.1)
        res_ohm = 1000 / (1 + plastic_conc[i] * 5)
        
        print(f"{i:<10} {plastic_conc[i]:<18.4f} {round(efficiency, 2):<16.2f} {round(power_out, 2):<12.2f} {round(degradation_rate, 4):<18.4f} {round(res_ohm, 2):<18.2f}")

# Run simulation and print >= 5 rows table
simulate_system(7)

# Neural Spiking Logic
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 0.8
run(100*ms)