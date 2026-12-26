import numpy as np
from brian2 import *

def simulate_adsorption_cycles(n_cycles=10):
    t = np.linspace(0, 100, n_cycles)
    efficiency = 0.94 - (0.015 * np.exp(t/20))
    stress = 10 * np.sin(t/5) + np.random.normal(0, 0.5, n_cycles)
    
    header = f"{'Cycle':<8} | {'Stress':<10} | {'Toxin':<10} | {'Eff':<8} | {'ResQ':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_cycles):
        toxin = 0.85 * np.exp(-t[i]/50)
        res_q = 12.4 + (t[i]/10)
        print(f"{i+1:<8} | {stress[i]:<10.2f} | {toxin:<10.2f} | {efficiency[i]:<8.2f} | {res_q:<8.2f}")

simulate_adsorption_cycles(6)

prefs.codegen.target = 'numpy'
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 1', reset='v = 0', method='exact')
group.I = [1.5, 0.8]
mon = SpikeMonitor(group)
run(100*ms)

print("\nFunctionalized Surface SMILES Core:")
print("C(C1=CC=CC=C1)CC(C2=CC=CC=C2)C-O-C(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")