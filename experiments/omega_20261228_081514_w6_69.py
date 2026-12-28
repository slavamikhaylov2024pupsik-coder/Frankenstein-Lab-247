import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run, start_scope

def simulate_cycle(cycles=6):
    data = []
    for i in range(cycles):
        efficiency = 0.85 + (np.random.rand() * 0.08)
        stress = 100 * np.exp(-0.1 * i)
        viscosity = 50 + (i * 12.5)
        stability = 1.0 - (abs(0.5 - (i/cycles))) * 0.2
        data.append([i, round(stress, 2), round(viscosity, 2), round(efficiency, 3), round(stability, 3)])
    return data

start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10*ms
G.I = 'rand()*10'
run(1*ms)

results = simulate_cycle(6)

print(f"{'Cycle_ID':<10}{'Stress_MPa':<14}{'Viscosity_cP':<16}{'Efficiency':<14}{'Stability_Index':<16}")
for row in results:
    print(f"{row[0]:<10}{row[1]:<14}{row[2]:<16}{row[3]:<14}{row[4]:<16}")

smiles = "O=S(=O)(NC(=O)O)NC(=O)O"
print(f"\nTarget Monomer SMILES: {smiles}")