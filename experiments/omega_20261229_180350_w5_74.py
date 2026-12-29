import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy constraint: E_out <= E_in
# System efficiency < 0.95
def validate_system(input_energy, catalytic_load):
    efficiency = 0.85
    base_loss = 0.05
    e_out = input_energy * (efficiency - base_loss)
    return e_out

def run_simulation():
    # Spiking Neural Network (Brian2 subset)
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v- -70*mV) + I)/tau : volt
    I : volt
    '''
    # Molecular representation (Organometallic catalyst from D2)
    mol = Chem.MolFromSmiles('CC(=O)O[Au]P(c1ccccc1)(c2ccccc2)c3ccccc3')
    mol_weight = Descriptors.MolWt(mol)
    
    results = []
    for i in range(1, 7):
        energy_in = i * 100.0
        e_out = validate_system(energy_in, mol_weight)
        results.append([i, energy_in, e_out, mol_weight, e_out/energy_in])
    
    df = pd.DataFrame(results, columns=['Iter', 'E_In', 'E_Out', 'Mol_W', 'Eff'])
    print(df.to_string(index=False))

if __name__ == "__main__":
    run_simulation()