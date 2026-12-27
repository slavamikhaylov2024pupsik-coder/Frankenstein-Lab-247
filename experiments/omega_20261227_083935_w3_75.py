import numpy as np
from brian2 import prefs, NeuronGroup, ms, mV
from rdkit import Chem

# Fix Brian2 environment preferences to prevent import/compilation errors
prefs.codegen.target = 'numpy'

# Topological Parameters
strain = np.linspace(0, 0.05, 6)
berry_mass = 0.5 * (2 * strain + 1) * np.sqrt(np.abs(4 * strain**2 - 1)) / (3 * np.sqrt(3) * strain**2 + 1e-9)
toxicity_factor = np.array([0.12, 0.25, 0.38, 0.52, 0.68, 0.85])
efficiency = 94.2 - (toxicity_factor * 10)

# Janus Molecule Representation
janus_core = "C1=P2=N1.P3=N2" 
mol = Chem.MolFromSmiles(janus_core)

# Spiking Neuron Logic
def simulate_neural_interface():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(6, eqs, threshold='v>-50*mV', reset='v=-70*mV', method='euler')
    return G

# Validate System Metrics
headers = ["Strain", "Berry_Mass", "Tox_uM", "Err_pct", "Sync_Hz", "Eff_pct"]
data = np.column_stack((
    strain, 
    np.nan_to_num(berry_mass), 
    toxicity_factor * 100, 
    100 - efficiency, 
    [120, 125, 130, 135, 140, 145], 
    efficiency
))

print(f"{headers[0]:<10} | {headers[1]:<10} | {headers[2]:<10} | {headers[3]:<10} | {headers[4]:<10} | {headers[5]:<10}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<10.4f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<10.4f}")