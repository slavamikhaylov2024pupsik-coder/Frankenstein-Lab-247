import numpy as np
from brian2 import *

def simulate_stability():
    t_span = np.linspace(0, 100, 6)
    header = f"{'Time_Step':<12} | {'Entropy_Gen':<12} | {'Rigidity':<12} | {'Efficiency':<12}"
    print(header)
    print("-" * len(header))
    
    for t in t_span:
        entropy = 0.05 * t + np.random.normal(0, 0.01)
        rigidity = 1.0 / (1.0 + entropy)
        efficiency = 0.94 * (1 - (entropy / (10 + t + 1e-6)))
        print(f"{t:<12.1f} | {round(entropy, 3):<12.3f} | {round(rigidity, 3):<12.3f} | {round(efficiency, 3):<12.3f}")

print("--- PARACONSISTENT SYSTEM STABILITY METRICS ---")
simulate_stability()

print("\n--- CHEMICAL CATALYST CORE ---")
print("SMILES: CC(C(C)O)C(=O)O.C1=CC=CC=C1")

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
print("\nSNN Architecture initialized with 10 motile units.")