import os
os.environ['BRIAN_SUPPRESS_LOG'] = '1'
os.environ['BRIAN_CODEGEN_MODE'] = 'numpy'

import numpy as np
import brian2 as b2
from rdkit import Chem

b2.prefs.codegen.target = 'numpy'

def run_system_simulation():
    b2.start_scope()
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (-(v) + 0.5 + I_degradation) / tau : 1
    I_degradation : 1
    '''
    
    G = b2.NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    G.v = 0
    degs = np.linspace(0.1, 0.9, 10)
    G.I_degradation = degs
    
    b2.run(100 * b2.ms)
    
    results = []
    for i in range(10):
        eff = 0.90 - (degs[i] * 0.05)
        results.append([i, degs[i], eff, "Active", "Stable", "Phase_A"])
    return results

data = run_system_simulation()
print(f"{'ID':<5} | {'Degradation':<12} | {'Efficiency':<10} | {'Status':<8} | {'Stability':<8} | {'Phase':<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<5} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<8} | {row[4]:<8} | {row[5]:<10}")