import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.94
ENERGY_IN = 1.0

def simulate_nmt_architecture():
    # Define Core Molecular Structure
    smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    # Neural simulation setup
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    M = SpikeMonitor(G)
    
    results = []
    # Generate 6 rows of data
    voltages = np.linspace(0.1, 0.6, 6)
    
    for v_in in voltages:
        # Energy conservation: E_out <= E_in and Efficiency < 95%
        energy_out = v_in * EFFICIENCY_LIMIT
        
        G.I_ext = v_in * volt
        run(10*ms)
        
        # Calculate state indicator
        state_val = 1 if len(M.t) > 0 else 0
        
        results.append([v_in, mw, energy_out, len(M.t), v_in/mw, state_val])
        
    return results

# Execute simulation
data = simulate_nmt_architecture()

# Print header
print(f"{'Input_V':<10} | {'Mol_Wt':<10} | {'E_out':<10} | {'Spikes':<10} | {'Ratio':<10} | {'Status'}")
print("-" * 75)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.3f} | {row[1]:<10.2f} | {row[2]:<10.3f} | {row[3]:<10} | {row[4]:<10.5f} | {row[5]}")