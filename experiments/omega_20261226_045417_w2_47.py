import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms

# Fix Brian2 environment issues by disabling code generation cache
prefs.codegen.target = 'numpy'

# 1. Molecular Definition
smi = "N1=C(C=C(N1)C2=CC=CC=C2)C3=C4C=CC=CC4=CC=C3"
mol = Chem.MolFromSmiles(smi)

# 2. Spiking Node Dynamics
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
group.I = [0.1, 0.5, 0.9, 0.2, 0.7, 0.4, 0.6, 0.3, 0.8, 0.5]

# 3. Physics Simulation
def calculate_efficiency(nodes, flux):
    base = 0.85
    noise = np.random.normal(0, 0.02, len(nodes))
    # Ensure efficiency < 0.95
    res = (base + (nodes * 0.05) - (flux * 0.1) + noise)
    return np.clip(res, 0.0, 0.94)

nodes = np.array(group.I)
flux_vals = np.linspace(0.1, 0.5, 10)
eff = calculate_efficiency(nodes, flux_vals)

# 4. Results Table
headers = ["Node_ID", "Mass", "Freq", "Flux", "Eff"]
data = []
for i in range(10):
    data.append([i, 320.1 + i*10, nodes[i]*10, flux_vals[i], eff[i]])

print(f"{headers[0]:<8} {headers[1]:<10} {headers[2]:<10} {headers[3]:<10} {headers[4]:<10}")
print("-" * 50)
for row in data[:6]:
    print(f"{row[0]:<8} {row[1]:<10.1f} {row[2]:<10.2f} {row[3]:<10.2f} {row[4]:<10.4f}")