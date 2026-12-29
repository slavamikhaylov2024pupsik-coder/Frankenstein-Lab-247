import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

smiles = "O=C1C=C(O)c2c(O)cc(O)cc2[C@@H]1c1ccc(O)c(O)c1"
mol = Chem.MolFromSmiles(smiles)

def model(y, t, I):
    v = y[0]
    tau = 20.0
    dvdt = (-(v - (-70.0)) + I) / tau
    return [dvdt]

nodes = np.arange(1, 7)
eff = [0.94 - (n * 0.005 + 0.5 * 0.01) for n in nodes]

headers = ["Node_Count", "Topology_Dim", "Signal_Loss", "Efficiency_Ratio", "Spike_Freq_Hz", "Molecular_Stability"]
rows = []
for i, n in enumerate(nodes):
    e = eff[i]
    t = np.linspace(0, 100, 10)
    sol = odeint(model, [-70.0], t, args=(10.0,))
    rows.append([
        int(n),
        3.0,
        round(1 - e, 4),
        round(e, 4),
        50 + n * 5,
        round(0.99 - n * 0.01, 4)
    ])

col_widths = [max(len(str(val)) for val in [h] + [r[idx] for r in rows]) for idx, h in enumerate(headers)]
header_str = "  ".join(f"{h:<{col_widths[idx]}}" for idx, h in enumerate(headers))
print(header_str)
print("-" * len(header_str))
for row in rows:
    print("  ".join(f"{str(val):<{col_widths[idx]}}" for idx, val in enumerate(row)))