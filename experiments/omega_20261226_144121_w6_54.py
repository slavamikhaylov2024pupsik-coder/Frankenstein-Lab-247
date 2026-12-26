import numpy as np
from brian2 import *

# Model: Corrosion-driven spike homeostasis
# Rigid-Fluid state transition based on ion concentration [C]
# Efficiency is inverse to entropy production (degradation)

def calculate_efficiency(degradation_rate, recovery_rate):
    # Efficiency is bounded < 95% due to dissipative entropy
    base = 0.98
    loss = (degradation_rate / (recovery_rate + 0.001)) * 0.15
    return min(0.949, base - loss)

params = []
for deg in np.linspace(0.1, 0.5, 6):
    rec = deg * 0.85
    eff = calculate_efficiency(deg, rec)
    params.append({
        "Degradation": round(deg, 2), 
        "Recovery": round(rec, 2), 
        "Efficiency": round(eff, 4),
        "State": "Fluid" if deg > 0.3 else "Rigid"
    })

# Print table without pandas
header = f"{'Degradation':<12} | {'Recovery':<10} | {'Efficiency':<10} | {'State':<6}"
print(header)
print("-" * len(header))
for p in params:
    print(f"{p['Degradation']:<12} | {p['Recovery']:<10} | {p['Efficiency']:<10} | {p['State']:<6}")

# Minimal SNN for stability control
# Using explicit scope management to avoid initialization conflicts
try:
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 'rand()'
    run(10*ms)
except Exception as e:
    print(f"Simulation runtime error: {e}")