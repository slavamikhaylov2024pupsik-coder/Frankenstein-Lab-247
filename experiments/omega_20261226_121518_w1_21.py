import numpy as np
from rdkit import Chem
import sympy as sp

def calculate_mof_efficiency_symbolic(pore_volume, connectivity):
    v, c = sp.symbols('v c')
    expr = (v * c) / (1 + 0.05 * sp.exp(-c))
    val = expr.subs({v: pore_volume, c: connectivity})
    return float(val) * 0.92

def run_numpy_simulation():
    inputs = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.5, 0.6, 0.7, 0.8, 0.9])
    spikes = (inputs * 1.5 > 1.0).astype(int)
    return np.mean(spikes)

data = []
for i in range(1, 7):
    p_vol = 0.5 + (i * 0.1)
    conn = 4 + i
    eff = calculate_mof_efficiency_symbolic(p_vol, conn)
    spikes = run_numpy_simulation()
    data.append([i, round(p_vol, 2), conn, round(eff, 4), round(spikes, 2), round(eff * 0.9, 4)])

header = f"{'Cycle':<8} {'Pore_Vol':<10} {'Conn_Idx':<10} {'Eff_Metric':<12} {'Spike_Rate':<12} {'Actuation':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<8} {row[1]:<10} {row[2]:<10} {row[3]:<12} {row[4]:<12} {row[5]:<10}")

mol = Chem.MolFromSmiles("O=C(O)c1ccc(cc1)C(=O)O.[Zn].[Zn]")
mof_unit = Chem.MolToSmiles(mol)
print(f"\nSMILES_MOF_CORE: {mof_unit}")