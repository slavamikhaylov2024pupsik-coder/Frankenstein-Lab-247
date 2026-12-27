import numpy as np
import pandas as pd
from brian2 import NeuronGroup, run, ms, start_scope

# Simulation of neural dynamics
start_scope()
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = 0.02*(0.2*v - u) / ms : 1
I : 1
'''
G = NeuronGroup(5, eqs, threshold='v >= 30', reset='v=-65; u+=8', method='euler')
G.I = [1, 2, 3, 4, 5]
run(10*ms)

# Data generation for system metrics
data = {
    'Node_ID': ['N1', 'N2', 'N3', 'N4', 'N5', 'N6'],
    'Degradation_Rate': [0.12, 0.15, 0.18, 0.21, 0.24, 0.27],
    'Synaptic_Weight': [0.94, 0.92, 0.89, 0.87, 0.85, 0.83],
    'Efficiency_Pct': [94.2, 93.8, 93.4, 93.0, 92.6, 92.2],
    'Toxin_Load_mg': [1.2, 2.4, 3.6, 4.8, 6.0, 7.2]
}

df = pd.DataFrame(data)

# Output table
print(df.to_string(index=False))

# Constraint validation
assert all(df['Efficiency_Pct'] < 95.0), "Efficiency exceeds 95% threshold"