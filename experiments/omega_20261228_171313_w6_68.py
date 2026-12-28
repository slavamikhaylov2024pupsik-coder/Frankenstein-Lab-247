import numpy as np
from rdkit import Chem
from brian2 import *
import tabulate

def simulate_stability(n_iterations=6):
    data = []
    base_efficiency = 92.5
    for i in range(n_iterations):
        jitter = np.random.normal(0, 0.2)
        efficiency = base_efficiency + jitter
        mol = Chem.MolFromSmiles('CCO')
        mw = Chem.Descriptors.MolWt(mol)
        data.append([i + 1, f"{efficiency:.2f}%", mw])
    
    print(tabulate.tabulate(data, headers=["Iteration", "Efficiency", "MolWeight"]))

simulate_stability()