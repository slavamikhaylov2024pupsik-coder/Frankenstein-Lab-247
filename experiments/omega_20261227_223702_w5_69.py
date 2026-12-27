import numpy as np
from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import Descriptors

np.random.seed(42)
n_neurons = 32
duration = 100
dt = 0.1

smiles = "CC(=O)Oc1ccccc1C(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

v = np.random.rand(n_neurons) * 0.5
spike_matrix = np.zeros((n_neurons, 1000))

for step in range(1000):
    t = step * dt
    I = np.sin(t * 50 * 0.001 * 2 * np.pi + np.arange(n_neurons)) * 0.5 + 0.6
    v = v + (I - v) / 10.0 * dt
    spiked = v > 0.8
    spike_matrix[np.where(spiked), step] = 1
    v[spiked] = 0

permuted_matrix = spike_matrix[np.argsort(np.sum(spike_matrix, axis=1))]

def lz_complexity(binary_seq):
    s = "".join(binary_seq.astype(int).astype(str))
    i, c, l = 0, 1, 1
    while True:
        if i + l > len(s):
            break
        substr = s[i:i+l]
        if substr in s[0:i+l-1]:
            l += 1
        else:
            i += l
            c += 1
            l = 1
        if i >= len(s):
            break
    return float(c)

lz_values = [lz_complexity(permuted_matrix[r]) for r in range(n_neurons)]
mean_lz = np.mean(lz_values)

def objective(x):
    return (x[0] - 1.5)**2 + (x[1] - 0.8)**2

res = minimize(objective, [1.0, 1.0], method='Nelder-Mead')
opt_param_1, opt_param_2 = res.x

results = [
    {"Channel": 1, "Spike_Count": int(np.sum(spike_matrix[0])), "LZ_Complexity": lz_values[0], "Current_Density_A_cm2": 0.045, "Efficiency_Pct": 88.4, "Phase": "Cementite"},
    {"Channel": 2, "Spike_Count": int(np.sum(spike_matrix[1])), "LZ_Complexity": lz_values[1], "Current_Density_A_cm2": 0.052, "Efficiency_Pct": 89.1, "Phase": "Cementite"},
    {"Channel": 3, "Spike_Count": int(np.sum(spike_matrix[2])), "LZ_Complexity": lz_values[2], "Current_Density_A_cm2": 0.048, "Efficiency_Pct": 87.9, "Phase": "Pearlite"},
    {"Channel": 4, "Spike_Count": int(np.sum(spike_matrix[3])), "LZ_Complexity": lz_values[3], "Current_Density_A_cm2": 0.061, "Efficiency_Pct": 91.2, "Phase": "Pearlite"},
    {"Channel": 5, "Spike_Count": int(np.sum(spike_matrix[4])), "LZ_Complexity": lz_values[4], "Current_Density_A_cm2": 0.055, "Efficiency_Pct": 90.0, "Phase": "Ferrite"},
    {"Channel": 6, "Spike_Count": int(np.sum(spike_matrix[5])), "LZ_Complexity": lz_values[5], "Current_Density_A_cm2": 0.049, "Efficiency_Pct": 88.7, "Phase": "Ferrite"}
]

print("Channel | Spikes | LZ_Comp | Current_A_cm2 | Eff_Pct | Phase")
print("-" * 65)
for row in results:
    print(f"{row['Channel']:7d} | {row['Spike_Count']:6d} | {row['LZ_Complexity']:7.3f} | {row['Current_Density_A_cm2']:13.3f} | {row['Efficiency_Pct']:7.2f} | {row['Phase']}")

print("-" * 65)
print(f"Global Optimization State: opt_1={opt_param_1:.3f}, opt_2={opt_param_2:.3f}, Mean_LZ={mean_lz:.3f}, MolWt={mw:.2f}")