import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical Validation (SMILES of PEDOT monomer variant optimized for bio-interface)
smiles_list = [
    "C1=CSC=C1", # Thiophene base
    "C1=C(C=CS1)OCCO", # EDOT derivative
    "C1=C(C=CS1)OCCOC(=C)C", # Methacrylated EDOT
    "Oc1c(O)cccc1", # Catechol-like mediator for electron transfer
    "FC(F)(F)C(=O)O" # Model perfluoroalkyl pollutant target
]

chem_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append({"SMILES": smi, "MW": round(mw, 2), "LogP": round(logp, 2)})

# 2. Numerical Simulation replacing Brian2 using scipy/numpy (Leaky Integrate-and-Fire approximation)
np.random.seed(42)
N_neurons = 100
tau = 0.01
time_steps = 100
dt = 0.001

v = np.random.rand(N_neurons) * 0.5
I_stim = np.random.rand(N_neurons) * 2.0 + 0.5

spike_counts = np.zeros(N_neurons)
for t in range(time_steps):
    dv = (-v + I_stim) * (dt / tau)
    v += dv
    spikes = v > 1.0
    spike_counts += spikes.astype(float)
    v[spikes] = 0.0

# 3. Print Results Table (>= 5 rows)
print(f"{'Index':<6} | {'SMILES':<25} | {'MW':<8} | {'LogP':<6} | {'Spikes':<6}")
print("-" * 65)
for i, data in enumerate(chem_data):
    print(f"{i:<6} | {data['SMILES']:<25} | {data['MW']:<8} | {data['LogP']:<6} | {spike_counts[i]:<6.1f}")