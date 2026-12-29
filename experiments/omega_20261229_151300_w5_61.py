import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Molecular scaffold for the interface
smiles = "c1cc(N=Nc2ccc(cc2)N=Nc3ccc(cc3)N=N)ccc1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Pure NumPy/SciPy simulation
tau = 0.02
v_rest = -0.070
threshold = -0.050
reset = -0.075

N = 100
v = np.full(N, v_rest)
I_ext = np.random.uniform(0.010, 0.020, N)
dt = 0.001
steps = 5

print(f"{'Step':<10} | {'Mean V':<10} | {'Spikes':<10}")
print("-" * 35)

for t in range(steps):
    dv = (-(v - v_rest) + I_ext) * (dt / tau)
    v += dv
    
    spikes = v >= threshold
    v[spikes] = reset
    
    print(f"{t:<10} | {np.mean(v):.6f}     | {np.sum(spikes):<10}")

print(f"\nSimulation complete. Molecular weight: {mw:.2f} Da")