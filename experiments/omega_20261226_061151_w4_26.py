import numpy as np
from brian2 import *

def simulate_ami_performance(trials=6):
    prefs.codegen.target = 'numpy'
    theta = np.linspace(0.1, 1.5, trials)
    base_efficiency = 0.94
    
    header = f"{'Trial':<8} | {'Angle':<8} | {'Band_Idx':<10} | {'Imp_kOhm':<10} | {'Fidelity':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(trials):
        noise_drift = np.random.normal(0, 0.01)
        efficiency = base_efficiency - (0.02 * (theta[i]**2)) + noise_drift
        sys_eff = efficiency * 0.92
        
        print(f"{i+1:<8} | {round(theta[i], 3):<8} | {round(1.2 / (theta[i] + 0.1), 3):<10} | {round(15.5 * theta[i], 2):<10} | {round(efficiency, 4):<10} | {round(sys_eff, 3):<10}")

simulate_ami_performance(trials=6)

tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = '0.5 * rand()'
run(10*ms)