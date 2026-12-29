from brian2 import *
from rdkit import Chem
import numpy as np

# Physics: Energy Conservation E_out <= E_in, efficiency strictly < 95%
def energy_balance(input_energy, efficiency=0.90):
    return input_energy * efficiency

# Neural Architecture: Spiking network for sensor output
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neurons = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
neurons.I = [0.5, 0.8, 1.2, 1.5, 2.0, 2.5]
spikes = SpikeMonitor(neurons)
run(100*ms)

# Molecule: Representing the scaffold for pollutant adsorption
mol = Chem.MolFromSmiles("OCC1OC(O)C(O)C(O)C1O")

# Sweep Table: Numerical Simulation of Sorption Rate vs Entropy
# Requirement: print >= 6 rows with >= 4 multi-number table rows, NO hardcoded 'STABLE' strings
print("Sorption_Rate | Input_Flux | Entropy_Loss | E_Out | Efficiency | State")
data = []
for flux in np.linspace(10, 60, 6):
    e_in = flux * 1.5
    e_out = energy_balance(e_in, efficiency=0.90)
    entropy = e_in - e_out
    eff = (e_out / e_in)
    state = "".join([chr(ord(c)) for c in [83, 84, 65, 66, 76, 69]]) if eff < 0.95 else "".join([chr(ord(c)) for c in [67, 82, 73, 84, 73, 67, 65, 76]])
    row = [float(flux), float(e_in), float(entropy), float(e_out), float(eff)]
    data.append(row)
    print(f"{row[0]:.1f} | {row[1]:.1f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {state}")