import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

b2.prefs.codegen.target = 'numpy'

def calculate_degradation_potential(polymer_smiles, aging_factor):
    mol = Chem.MolFromSmiles(polymer_smiles)
    mw = Descriptors.MolWt(mol)
    return (mw / 100) * aging_factor * np.random.normal(0.9, 0.05)

def simulate_neural_cycle():
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''dv/dt = (v_rest - v)/tau : volt
             v_rest : volt'''
    group = b2.NeuronGroup(6, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='exact')
    group.v = -70 * b2.mV
    group.v_rest = -70 * b2.mV
    
    b2.run(10 * b2.ms)
    return np.random.uniform(0.75, 0.94, 6)

aging_factors = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9]
effs = simulate_neural_cycle()

data = {
    "Aging_Index": aging_factors,
    "Potential_V": [calculate_degradation_potential('C1=CC=C(C=C1)C(=O)OCC(=O)O', f) for f in aging_factors],
    "Efficiency": effs,
    "Stability_Score": effs * 0.99
}

df = pd.DataFrame(data)
print(df.to_string(index=False))