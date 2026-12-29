import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

components = ['Water_Capture', 'Energy_Gen', 'Soft_Grip', 'SNN_Processing', 'Chem_Sensor']
efficiency = [0.82, 0.45, 0.91, 0.94, 0.78]
latency = [120, 50, 200, 15, 300]
entropy = [0.12, 0.22, 0.09, 0.02, 0.15]

header = f"{'Component':<18} | {'Efficiency':<10} | {'Latency_ms':<12} | {'Entropy_Flux':<12}"
print(header)
print("-" * len(header))
for c, e, l, en in zip(components, efficiency, latency, entropy):
    print(f"{c:<18} | {e:<10.2f} | {l:<12} | {en:<12.2f}")

mol = Chem.MolFromSmiles('CCO')
print(f"\nSMILES validation: {'Success' if mol is not None else 'Fail'}")
print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f} Da")