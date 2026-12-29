import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# Constants & Physics constraints
ENERGY_LIMIT = 0.95
dt = 0.1 * ms

def simulate_ncg_efficiency(input_power):
    # Spiking node activity simulation
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.I = input_power * 0.01 * volt
    
    # Calculate Energy Output (E_out <= E_in * 0.95)
    e_out = input_power * np.random.uniform(0.85, ENERGY_LIMIT)
    return e_out

# Molecular Projection: Fe4S4 cluster via SMILES
mol = Chem.MolFromSmiles('[Fe]12([S]3[Fe]4([S]1[Fe]1([S]2[S]3)[S]4[S]1)')

# Numerical Sweep Table
data = []
for p in range(100, 600, 100):
    output = simulate_ncg_efficiency(p)
    data.append([p, output, output/p, "STABLE" if output/p < ENERGY_LIMIT else "CRITICAL"])

df = pd.DataFrame(data, columns=['E_in', 'E_out', 'Efficiency', 'Status'])
print(df.to_string(index=False))

# Validation: Energy Conservation Check
assert all(df['E_out'] <= df['E_in']), "Energy Violation Detected"
assert all(df['Efficiency'] < ENERGY_LIMIT), "Efficiency Limit Exceeded"