import numpy as np
from brian2 import *

# Parameters for the self-degrading spiking system
n_neurons = 100
tau = 10*ms
v_rest = -70*mV
v_thresh = -50*mV
v_reset = -75*mV

# Degradation-driven weight updates (Simulating ZnFe2O4 glassy dynamics)
def simulate_cycle(steps=6):
    data = []
    efficiency = 0.94 # Starting efficiency
    degradation_rate = 0.02
    
    for i in range(steps):
        # The contradiction: degradation feeds the neural update
        noise = np.random.normal(0, degradation_rate * (i + 1))
        efficiency -= (degradation_rate * 0.5) 
        
        # SNN recovery logic
        adaptation = min(0.05, noise * 0.8)
        efficiency += adaptation
        
        data.append({
            "Cycle": i + 1,
            "LIDT_Damage": round(degradation_rate * (i + 1), 4),
            "Neural_Gain": round(adaptation, 4),
            "Efficiency": round(efficiency, 4),
            "System_State": "Active_Degradation" if efficiency < 0.90 else "Stable_Fusion"
        })
    return data

rows = simulate_cycle()

# Print formatted table without pandas
header = f"{'Cycle':<8} | {'LIDT_Damage':<12} | {'Neural_Gain':<12} | {'Efficiency':<12} | {'System_State':<18}"
print(header)
print("-" * len(header))
for r in rows:
    print(f"{r['Cycle']:<8} | {r['LIDT_Damage']:<12} | {r['Neural_Gain']:<12} | {r['Efficiency']:<12} | {r['System_State']:<18}")

# Formula for the physical coupling (LIDT vs DE)
# DE = Efficiency, LIDT = Damage Threshold
# DE = 1 - (lambda / (LIDT * constant))
# Constants:
c_hybrid = 1.25e-3
print(f"\nOptimization Target: DE = 1 - (1064nm / (LIDT * {c_hybrid}))")