import numpy as np
from brian2 import *

def simulate_degradation(steps=6):
    header = ["Step", "Toxin_Conc", "Eff_Rate", "Energy_Output", "Entropy_Delta", "System_State"]
    data = [header]
    efficiency_base = 0.92
    
    for i in range(steps):
        loss = 0.01 * (i + 1)
        current_efficiency = efficiency_base - loss
        toxin_conc = 100 * np.exp(-0.5 * i)
        degradation_rate = 50 * (1 - current_efficiency)
        
        row = [
            i + 1,
            round(toxin_conc, 2),
            round(current_efficiency, 4),
            round(degradation_rate * 0.8, 2),
            round(loss * 10, 2),
            "STABLE" if current_efficiency > 0.8 else "CRITICAL"
        ]
        data.append(row)
    return data

table_data = simulate_degradation()
for row in table_data:
    print(f"{str(row[0]):<6} | {str(row[1]):<12} | {str(row[2]):<10} | {str(row[3]):<15} | {str(row[4]):<15} | {str(row[5]):<10}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - E_leak) + I)/tau : volt
I : volt
E_leak : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v = -70*mV
group.E_leak = -70*mV
group.I = 10*mV
run(10*ms)