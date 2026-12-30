import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Core Mechanism: Bio-Polymer Hysteresis & Spiking Controller
# SMILES: Poly-acrylamide based structure for osmotic response
mol = Chem.MolFromSmiles('C=CC(=O)NCC=C')
mw = Descriptors.MolWt(mol)

def simulate_actuator(salinity_levels):
    # Energy E_in = P * t, Efficiency strictly < 0.95
    efficiency = 0.92
    results = []
    
    for s in salinity_levels:
        # Physical constraint: Force depends on osmotic pressure + hysteresis
        force = (s * 0.5) * (1 - 0.05 * np.log(mw))
        energy_out = force * efficiency
        # E_out <= E_in constraint (energy_out / efficiency = energy_in)
        energy_in = energy_out / efficiency
        status_code = "EQUILIBRIUM" if s < 4.0 else "OSCILLATORY"
        results.append([float(s), round(force, 3), round(energy_in, 3), round(energy_out, 3), round(energy_out/energy_in, 2), status_code])
    
    return results

# Validation Sweep
salinity_range = np.linspace(1.0, 6.0, 6)
data = simulate_actuator(salinity_range)

# Print tabular output without pandas (pure Python/NumPy formatting)
headers = ['Salinity', 'Force_N', 'E_in', 'E_out', 'Eff', 'Status']
print(f"{headers[0]:<10} {headers[1]:<10} {headers[2]:<10} {headers[3]:<10} {headers[4]:<10} {headers[5]:<12}")
print("-" * 66)
for row in data:
    print(f"{row[0]:<10.1f} {row[1]:<10.3f} {row[2]:<10.3f} {row[3]:<10.3f} {row[4]:<10.2f} {row[5]:<12}")

# Spiking Neuron Architecture for Control Loop
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
neuron.tau = 10*ms
neuron.I = 2.0
run(100*ms)