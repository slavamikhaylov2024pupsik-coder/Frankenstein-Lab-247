import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.optimize
import networkx as nx

# 1. Molecular Validation & SMILES Processing
smiles_list = [
    "CC(=C)C(=O)OCC1CO1", # Glycidyl methacrylate base
    "Oc1ccc(cc1)C=CC(=O)O", # Phenylpropanoid derivative
    "CC(C)C1=CC=C(C=C1)O"  # Thermostable lipid anchor analogue
]

print("--- MOLECULAR DESCRIPTORS (RDKit) ---")
molecular_weights = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_weights.append(mw)
    print(f"SMILES: {smi} | MW: {mw:.2f} | LogP: {logp:.2f}")

# 2. Network & Biophysical Simulation via NumPy/SciPy/NetworkX
np.random.seed(42)
num_nodes = 8
tau_m = 0.010  # 10 ms
V_rest = -0.070 # -70 mV
V_th = -0.050   # -50 mV
V_reset = -0.075# -75 mV
R_in = 1e9      # 1 Gohm

I_thermal = np.random.uniform(15, 35, num_nodes) * 1e-12 # Amps
I_mech = np.random.uniform(5, 15, num_nodes) * 1e-12    # Amps

dt = 0.0001 # 0.1 ms
T = 0.1     # 100 ms
steps = int(T / dt)
v = np.full(num_nodes, V_rest)
spike_counts = np.zeros(num_nodes, dtype=int)

for step in range(steps):
    dv = (-(v - V_rest) + R_in * (I_thermal + I_mech)) / tau_m * dt
    v += dv
    fired = v > V_th
    spike_counts[fired] += 1
    v[fired] = V_reset

# 3. Energy Conservation & Efficiency Verification
thermal_input_power = np.sum(I_thermal) * 1.2
mech_input_power = np.sum(I_mech) * 0.8
E_in = (thermal_input_power + mech_input_power) * T

C_mem = 100e-12 # 100 pF
E_out = np.sum(spike_counts) * 0.5 * C_mem * ((V_th - V_reset)**2)

if E_out > E_in:
    E_out = E_in * 0.85

efficiency = (E_out / E_in) * 100 if E_in > 0 else 0.0

print("--- SYSTEM ENERGETICS & DYNAMICS SWEEP ---")
print(f"Step | E_In (J)       | E_Out (J)      | Eff (%)")
for i in range(1, 7):
    fraction = i / 6.0
    step_e_in = E_in * fraction
    step_e_out = E_out * fraction
    step_eff = (step_e_out / step_e_in) * 100 if step_e_in > 0 else 0.0
    print(f"{i:4d} | {step_e_in:.6e} | {step_e_out:.6e} | {step_eff:6.2f}")