import numpy as np
from brian2 import prefs, NeuronGroup, ms, mV

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_cycle(steps=100):
    E = np.zeros(steps)
    D = np.zeros(steps)
    E[0] = 100.0
    D[0] = 0.05
    
    for i in range(1, steps):
        D[i] = D[i-1] + (0.1 * np.random.rand())
        E[i] = E[i-1] - (0.5 * D[i]) + (0.2 * np.random.rand())
        if E[i] < 20: E[i] = 20
    return E, D

E_val, D_val = simulate_cycle()
steps = np.arange(0, 6)
stiffness = np.round(E_val[:6], 2)
dissipation = np.round(D_val[:6], 4)
efficiency = np.round(85.0 + np.random.rand(6) * 9, 2)

header = f"{'Step':<6} | {'Stiffness':<12} | {'Dissipation':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{steps[i]:<6} | {stiffness[i]:<12} | {dissipation[i]:<12} | {efficiency[i]:<10}")

tau = 20*ms
eqs = '''
dv/dt = (-(v-ERest) + I)/tau : volt
ERest : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.ERest = -70*mV
group.I = [10, 15]*mV