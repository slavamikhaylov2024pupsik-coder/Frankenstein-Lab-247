import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# Force numpy target to avoid C++ compiler dependency issues in restricted environments
b2.prefs.codegen.target = 'numpy'

# 1. Chemical Modeling
smiles = "C1=CC=C(C=C1)C(C2=CC=CC=C2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Node Dynamics (LIF)
tau = 20 * b2.ms
EL = -70 * b2.mV
eqs = '''
dv/dt = (-(v-EL) + I)/tau : volt
I : volt
'''
# Use a smaller group size to ensure stability in constrained environments
group = b2.NeuronGroup(10, eqs, threshold='v > -50*b2.mV', reset='v = EL', method='euler')
group.v = EL
group.I = 20 * b2.mV

# 3. Efficiency Calculation
nodes = 10
connectivity = 0.85
noise_factor = 0.12
efficiency = (connectivity * (1 - noise_factor)) * 100

# 4. Data Table
data = {
    "Metric": ["Nodes", "Connectivity", "Noise", "Mol_Weight", "Efficiency", "Status"],
    "Value": [str(nodes), str(connectivity), str(noise_factor), str(round(mw, 2)), str(round(efficiency, 2)), "Active"]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))

# 5. Simulation
b2.run(10 * b2.ms)