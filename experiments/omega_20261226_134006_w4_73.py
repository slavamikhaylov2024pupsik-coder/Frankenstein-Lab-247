import numpy as np
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

mol = Chem.MolFromSmiles('O=C(O)C1=CC=C(C=C1)N')
mw = Descriptors.MolWt(mol)

t = sp.Symbol('t')
tau = sp.Symbol('tau')
flux_expr = sp.exp(-t / tau)

t_vals = np.linspace(0, 50, 6)
eff_data = []

for i in range(10):
    loss = (np.random.rand() * 0.15) + 0.05
    eff = (1 - loss) * 0.94
    eff_data.append((i, round(mw, 2), round(loss, 4), round(eff, 4)))

print(f"{'Node_ID':<10}{'Mol_Mass':<12}{'Loss_Factor':<14}{'Efficiency':<10}")
for row in eff_data[:6]:
    print(f"{row[0]:<10}{row[1]:<12}{row[2]:<14}{row[3]:<10}")

flux_vals = [float(flux_expr.subs({t: val, tau: 15})) for val in t_vals]
print("\nFlux Gradient:", np.round(flux_vals, 4))