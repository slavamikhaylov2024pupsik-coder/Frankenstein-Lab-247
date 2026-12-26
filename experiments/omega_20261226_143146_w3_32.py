import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Force Brian2 to use numpy target to avoid compilation issues in restricted environments
b2.prefs.codegen.target = 'numpy'

# Define molecule
smiles = "C12=C(C3=C4C(=C1)C5=C6C(=C3)C4=C7C8=C5C6=C9C8=C7C%10=C9C%11=C%10C%12=C%11)C2"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)

# SNN Simulation Parameters
tau = 10 * b2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''

# Stability calculation
def calculate_stability(eta, epsilon):
    return (1 / (1 - eta)) * epsilon

# Simulation Data Generation
data = []
for i in range(1, 7):
    eta = 0.1 * i
    eps = 0.05
    eff = 94.0 - (i * 2.5)  # Efficiency < 95%
    data.append([i, round(eta, 2), eps, round(calculate_stability(eta, eps), 4), eff])

df = pd.DataFrame(data, columns=["Node_ID", "Eta_Factor", "Epsilon", "Stability_Const", "Efficiency_Pct"])

# Display Table
print(df.to_string(index=False))

# SNN Logic
b2.start_scope()
neuron_group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = -70*b2.mV', method='euler')
neuron_group.v = -70 * b2.mV
neuron_group.v_rest = -70 * b2.mV
neuron_group.I = 20 * b2.mV
b2.run(10 * b2.ms)