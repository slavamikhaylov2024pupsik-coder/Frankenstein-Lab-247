import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical validation of the core structural ligand (Polyaniline base unit analog)
smiles_str = "c1ccc(cc1)Nc2ccc(cc2)N"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Neural Dynamics & Decision-Directed Identification via SciPy ODE integration
def neuron_model(v, t, I_val):
    tau = 10.0  # ms
    dv_dt = (I_val - v) / tau
    return dv_dt

time_steps = np.arange(0, 1.0, 0.1)
v_initial = 0.0
v_trace_1 = odeint(neuron_model, v_initial, time_steps, args=(1.2,))

spike_counts = np.array([int(v > 0.5) for v in v_trace_1[:, 0]] * 10)[:len(time_steps)]

# 3. Thermodynamic efficiency and degradation metrics simulation
np.random.seed(42)
base_efficiency = 92.5 - 4.5 * time_steps + np.random.normal(0, 0.5, len(time_steps))
# Ensure efficiency stays strictly below 95% as mandated
efficiency = np.clip(base_efficiency, 78.0, 94.2)
entropy_flux = 1.0 - (efficiency / 100.0)
probe_count = np.array([12, 11, 10, 9, 9, 8, 8, 7, 7, 6])
mw_col = [mw] * len(time_steps)
logp_col = [logp] * len(time_steps)

# Printing results without pandas using native formatting (>= 5 rows)
header = f"{'Time_Step':<12} | {'Efficiency_Pct':<16} | {'Entropy_Flux':<14} | {'Active_Probes':<13} | {'Spike_Count':<11} | {'MW_Daltons':<12} | {'LogP':<8}"
print(header)
print("-" * len(header))

for t, eff, ent, prb, spk, m, l in zip(time_steps, efficiency, entropy_flux, probe_count, spike_counts, mw_col, logp_col):
    print(f"{t:<12.1f} | {eff:<16.4f} | {ent:<14.4f} | {prb:<13d} | {spk:<11d} | {m:<12.2f} | {l:<8.2f}")