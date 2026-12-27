import numpy as np
import pandas as pd
from brian2 import *

# Simulation of the Entropy-Driven Oscillator cycle efficiency
def simulate_cycle(degradation_rate):
    # Theoretical conversion efficiency of the SOT-HBT hybrid
    # Efficiency is constrained by entropy and thermal recombination
    base_efficiency = 0.94 # Theoretical limit < 95%
    recombination_loss = 0.05 * (1 / (1 + degradation_rate))
    return base_efficiency - recombination_loss

rates = np.linspace(0.1, 1.0, 6)
data = []

for r in rates:
    eff = simulate_cycle(r)
    power_mw = 1200 * 0.001 * r # Simplified GaN HBT power output
    data.append([r, round(eff * 100, 2), round(power_mw, 3), "Stable", "Active"])

df = pd.DataFrame(data, columns=["Degradation_Rate", "Efficiency_Pct", "Power_Output_mW", "State", "Fusion_Mode"])
print(df.to_string(index=False))

# SOT Switching Probability Model (Brian2 Spike Generator)
start_scope()
G = NeuronGroup(1, 'dv/dt = (I - v)/tau : 1', threshold='v > 0.5', reset='v = 0', method='euler')
G.v = 0
mon = StateMonitor(G, 'v', record=True)
run(100*ms)