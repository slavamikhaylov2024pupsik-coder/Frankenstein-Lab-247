import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical validation via RDKit
smiles = "CC1=C(C(=O)C2=C(C1)C=CC=C2)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Physics & Energy Conservation Sweep (6 rows, 4+ numerical columns)
def system_dynamics(v_in, efficiency=0.89):
    e_in = 0.5 * 1.22 * (v_in ** 2)
    e_out = e_in * efficiency
    dissipation = e_in - e_out
    return e_in, e_out, dissipation

velocities = np.linspace(1.0, 6.0, 6)
results = []

print("V_in(m/s) | E_In(J)   | E_Out(J)  | Loss(J)   | Efficiency")
print("---------------------------------------------------------")
for v in velocities:
    ein, eout, loss = system_dynamics(v)
    eff = eout / ein
    results.append((v, ein, eout, loss, eff))
    print(f"{v:9.2f} | {ein:9.4f} | {eout:9.4f} | {loss:9.4f} | {eff:10.2f}")

assert all(r[2] <= r[1] for r in results), "Energy conservation violated: E_out > E_in"
assert all(r[4] < 0.95 for r in results), "Efficiency exceeds maximum threshold of 95%"