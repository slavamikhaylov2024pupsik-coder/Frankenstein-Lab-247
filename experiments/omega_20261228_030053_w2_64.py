import numpy as np
import networkx as nx
from scipy import signal
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_str = "CC(=O)Nc1ccc(O)cc1"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

np.random.seed(42)

time_steps = 4
efficiency_records = []
lz_values = []

def compute_lz_complexity(binary_matrix):
    flattened = "".join(binary_matrix.flatten().astype(str))
    n = len(flattened)
    if n == 0:
        return 0.0
    complexity = 1
    u, v = 0, 1
    while v < n:
        if flattened[u:v] in flattened[:u]:
            v += 1
        else:
            complexity += 1
            u = v
            v += 1
    return complexity / (n / np.log2(n + 1))

for step in range(time_steps):
    raw_signals = np.random.rand(20, 10)
    b, a = signal.butter(3, 0.2)
    filtered = signal.filtfilt(b, a, raw_signals, axis=0)
    spike_mat = (filtered > np.mean(filtered)).astype(int)
    
    lz = compute_lz_complexity(spike_mat)
    lz_values.append(lz)
    
    eff = 85.0 - 2.5 * step + 1.2 * np.random.randn()
    eff = max(70.0, min(94.5, eff))
    efficiency_records.append((step, mw, logp, lz, eff))

print("=" * 80)
print(f"{'Step':<6} | {'MolWt':<8} | {'LogP':<6} | {'LZ_Comp':<10} | {'Efficiency(%)':<15} | {'Status':<10}")
print("-" * 80)

for row in efficiency_records:
    s, m, l, lz, eff = row
    status = "STABLE" if eff > 80 else "DRIFT"
    print(f"{s:<6} | {m:<8.2f} | {l:<6.2f} | {lz:<10.4f} | {eff:<15.2f} | {status:<10}")

print("-" * 80)
print(f"{'MEAN':<6} | {mw:<8.2f} | {logp:<6.2f} | {np.mean(lz_values):<10.4f} | {np.mean([r[4] for r in efficiency_records]):<15.2f} | {'OPTIMAL':<10}")
print(f"{'MAX':<6} | {mw:<8.2f} | {logp:<6.2f} | {np.max(lz_values):<10.4f} | {np.max([r[4] for r in efficiency_records]):<15.2f} | {'PEAK':<10}")
print("=" * 80)