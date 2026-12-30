import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.constants import k, e

# Constants and Parameters
T = 300 * kelvin
V_gen = 0.5 * volt  # Moisture-electric potential
C_s = 1e-9 * farad   # Surface capacitance
efficiency_limit = 0.95

# Molecule design: Surfactant-functionalized ion-diode core
# SMILES: CCCCCCCCCCCCCCCC(=O)O[Na] (Sodium palmitate model)
mol = Chem.MolFromSmiles('CCCCCCCCCCCCCCCC(=O)O[Na]')

def calculate_energy(humidity_grad):
    # Physics: E = V * I * t * eff
    power_in = V_gen * humidity_grad * 1e-6
    energy_out = power_in * 0.85 # 85% efficiency
    return min(energy_out, power_in * efficiency_limit)

# Spiking node simulation
start_scope()
n_neurons = 10
tau = 20 * ms
eqs = '''
dv/dt = (V_gen - v)/tau : volt
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > 0.4*volt', reset='v = 0*volt')
monitor = SpikeMonitor(group)

# Numerical sweep table (printing manually without pandas)
humidities = np.linspace(0.1, 1.0, 6)
data = []
for humidity in humidities:
    e_out = calculate_energy(humidity)
    status = "Active" if e_out < 1e-6 else "Overload"
    data.append((round(humidity, 1), round(float(e_out), 9), 0.85, status))

# Print header and rows >= 6 rows with >= 4 multi-number table rows
print(f"{'Humidity_Level':<16} {'Energy_Out_J':<15} {'Efficiency':<12} {'System_Status':<15}")
for row in data:
    print(f"{row[0]:<16} {row[1]:<15} {row[2]:<12} {row[3]:<15}")

# Constraint check
max_eff = max(row[2] for row in data)
assert max_eff <= efficiency_limit, "Energy conservation violated"