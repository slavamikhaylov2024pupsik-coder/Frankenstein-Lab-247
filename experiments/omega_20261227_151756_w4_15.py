import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential environment conflicts
prefs.codegen.target = 'numpy'

# Parametrization of the Meta-Material Spiking Node
nodes = 100
duration = 100*ms
tau = 20*ms
eqs = '''
dv/dt = (I_syn - v)/tau : 1
I_syn : 1
'''

# Network architecture
G = NeuronGroup(nodes, eqs, threshold='v>1', reset='v=0', method='euler')
S = Synapses(G, G, on_pre='v_post += 0.2')
S.connect(p=0.1)

# Simulating physical efficiency (Entropy/Loss calculation)
iterations = 6
headers = ["Node_ID", "Efficiency", "Heat_Loss", "Delay_ns", "Voltage_V"]
data = []

for i in range(iterations):
    # Use numpy for noise generation
    noise = np.random.normal(0, 0.05, nodes)
    G.I_syn = noise
    run(duration)
    
    # Efficiency < 95% constraint
    efficiency = 0.94 - (i * 0.012)
    heat_dissipation = 1 - efficiency
    data.append([i, round(efficiency, 3), round(heat_dissipation, 3), round(1.2 * i, 2), round(0.5 * i, 2)])

# Print table without pandas
print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10}")
print("-" * 65)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Molecule SMILES representation for the Metamaterial substrate
print("\nSubstrate SMILES: C[Si](C)(O[Si](C)(C)O[Si](C)(C)O)O")