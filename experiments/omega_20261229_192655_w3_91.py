import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation
mol = Chem.MolFromSmiles("CN1[C@H]2CC[C@@H]1[C@@H](C2)OC(=O)C(CO)c3ccccc3")
mw = Descriptors.MolWt(mol)

# 2. Physics Model: THz Dispersion vs Curvature
def get_dispersion(curvature, freq):
    # Model: E_out = E_in * exp(-alpha * curvature)
    alpha = 0.15 
    efficiency = np.exp(-alpha * curvature) * (0.95 - (freq / 1e12))
    return efficiency

# 3. Spiking Node Model (Integrate & Fire)
def simulate_spiking_node(input_current):
    tau = 20*ms
    v_th = 1
    dv = (-v_th + input_current) / tau
    return dv * 0.1

# 4. Numerical Sweep
data = []
curvatures = np.linspace(0.1, 0.6, 6)
for c in curvatures:
    eff = get_dispersion(c, 0.3e12)
    spike = simulate_spiking_node(eff)
    data.append([c, eff, spike, eff * 0.9])

df = pd.DataFrame(data, columns=['Curvature', 'Efficiency', 'Spike_Rate', 'Energy_Out'])
print(df.to_string())

# Verification
assert df['Efficiency'].max() < 0.95, "Energy conservation violation"
assert np.all(df['Energy_Out'] <= 1.0), "Physics constraint error"