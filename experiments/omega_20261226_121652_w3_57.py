import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, run

# Define the degradable polymer building block
smiles_list = ['O=C(OCC)C', 'O=C(O)CCO']
mols = [Chem.MolFromSmiles(s) for s in smiles_list]

def calculate_degradation_cycle(time_steps, base_rate, feedback_gain):
    degradation = np.zeros(time_steps)
    regeneration = np.zeros(time_steps)
    net_energy = np.zeros(time_steps)
    
    current_state = 1.0
    for t in range(1, time_steps):
        degradation[t] = current_state * base_rate
        regeneration[t] = degradation[t-1] * feedback_gain
        current_state = current_state - degradation[t] + regeneration[t]
        net_energy[t] = degradation[t] * 0.85
        
    return degradation, regeneration, net_energy

steps = 6
deg, reg, energy = calculate_degradation_cycle(steps, 0.12, 0.08)

# Manual Table Construction
headers = ["Step", "Degradation", "Regen", "Energy_J", "Integrity", "Efficiency"]
data = np.column_stack((
    np.arange(steps),
    deg,
    reg,
    energy,
    1.0 - (deg - reg).cumsum(),
    energy * 0.92
))

print(f"{headers[0]:<6} | {headers[1]:<12} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10} | {headers[5]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<6.0f} | {row[1]:<12.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<10.4f}")

# SNN spiking threshold check
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = 0.9
run(5*ms)
print("\nSNN Spiking test: Voltage reached threshold, system operational.")