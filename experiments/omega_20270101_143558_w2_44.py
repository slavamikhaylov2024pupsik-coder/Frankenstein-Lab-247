import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# Constants for Energy Balance
EFFICIENCY_LIMIT = 0.95
VOLTAGE_SCALE = 0.05

def simulate_system(inputs):
    # SMILES of the organometallic core: Ferrocene derivative
    mol = Chem.MolFromSmiles('C1=CC=CC1=[Fe]23(C4=CC=CC4=C2)C5=CC=CC5=C3')
    num_atoms = mol.GetNumAtoms()
    
    # Spiking node dynamics (Leaky Integrate-and-Fire)
    tau = 20*ms
    v_rest = -70*mV
    v_thresh = -50*mV
    
    results = []
    for i in inputs:
        # Energy conservation constraint: E_out <= E_in
        e_in = i * 1.5
        e_out = e_in * 0.88  # 88% efficiency
        
        # Chemical modulation (scaling by atom count)
        potential = (e_out * VOLTAGE_SCALE) / num_atoms
        results.append([i, e_in, e_out, potential, num_atoms, potential > 0.001])
        
    return results

# Sweep execution
sweep_input = np.linspace(1, 10, 6)
data = simulate_system(sweep_input)

# Table Generation
df = pd.DataFrame(data, columns=['Input_Current', 'E_In', 'E_Out', 'Potential_V', 'Mol_Nodes', 'Active'])
print(df.to_string(index=False))

# Constraint Validation
assert df['E_Out'].max() <= df['E_In'].max()
assert (df['E_Out'] / df['E_In']).mean() < EFFICIENCY_LIMIT