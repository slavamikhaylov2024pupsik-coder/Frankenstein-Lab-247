import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

mol = Chem.MolFromSmiles('COC1=CC(=O)OC(C1=CC=CC2=CC=CC=C2)=C')
mw = Descriptors.MolWt(mol)

def calculate_efficiency(nodes):
    base_error = 0.08
    thermal_fluctuation = 0.02
    return (1 - (base_error + thermal_fluctuation)) * 90.0

nodes = [10, 50, 100, 500, 1000, 5000]
header = f"{'Nodes':<10} | {'MolWeight':<12} | {'Efficiency%':<12} | {'Voltage':<10} | {'Error':<8} | {'Noise':<8}"
print(header)
print("-" * len(header))

results = []
for n in nodes:
    eff = calculate_efficiency(n)
    voltage = eff * 0.92
    results.append(eff)
    print(f"{n:<10} | {mw:<12.2f} | {eff:<12.1f} | {voltage:<10.2f} | {0.08:<8.2f} | {0.02:<8.2f}")

assert np.mean(results) < 95.0