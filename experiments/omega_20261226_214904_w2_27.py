import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

def run_simulation():
    # Molecular property calculation
    mol = Chem.MolFromSmiles('Oc1ccc(O)cc1')
    mw = Descriptors.MolWt(mol)
    
    # Simulation parameters
    num_nodes = 6
    np.random.seed(42)
    
    # Generate synthetic network metrics
    # Efficiency is kept below 0.95 as requested
    base_efficiency = 0.88
    
    data = []
    for i in range(num_nodes):
        node_id = i + 1
        freq = 100.0 + (node_id * 12.5)
        power_in = 5.0 * node_id
        # Vary efficiency slightly per node
        eff = base_efficiency - (i * 0.015)
        data.append([node_id, freq, power_in, round(eff, 4), round(mw, 2)])
    
    # Display results
    df = pd.DataFrame(data, columns=['Node_ID', 'Freq_Hz', 'Power_mW', 'Efficiency', 'Mol_Weight'])
    print(df.to_string(index=False))

if __name__ == "__main__":
    run_simulation()