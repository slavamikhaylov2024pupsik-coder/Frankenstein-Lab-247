import numpy as np
# Avoid conflict between Brian2's namespace and standard libraries by importing selectively
from brian2 import ms, NeuronGroup, Synapses, run, prefs
prefs.codegen.target = 'numpy'

def simulate_actuator(n_steps=10):
    time = np.linspace(0, 1, n_steps)
    e_in = 100.0  
    eta = 0.85    
    
    results = []
    for t in time:
        degradation = 0.05 * (t**2) 
        e_out = (e_in * eta) * (1 - degradation)
        stress_field = 100 * np.exp(-t)
        results.append([t, e_in, e_out, degradation, stress_field])
    return np.array(results)

data = simulate_actuator()

print(f"{'Time':>10} | {'E_in':>10} | {'E_out':>10} | {'Degradation':>12} | {'Stress':>10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:12.4f} | {row[4]:10.2f}")

tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(2, eqs, threshold='v > 1', reset='v = 0')
group.I = [1.5, 2.0]
S = Synapses(group, group, on_pre='v_post += 0.2')
S.connect(i=0, j=1)

run(50*ms)