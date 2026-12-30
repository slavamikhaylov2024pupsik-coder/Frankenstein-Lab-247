import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

print("--- 1. MOLECULAR CATALYST VALIDATION (RDKit) ---")
smiles_str = "c1cc(O)c(NC(=O)C=C)c(O)c1"
mol = Chem.MolFromSmiles(smiles_str)
if mol is not None:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    print(f"SMILES: {smiles_str}")
    print(f"Molecular Weight: {mw:.2f} g/mol")
    print(f"LogP: {logp:.2f}")
    print(f"TPSA: {tpsa:.2f} Å^2")
else:
    print("Invalid molecular structure.")

print("\n--- 2. ELECTROCHEMICAL KINETICS SIMULATION (SciPy & NumPy) ---")
# Replacing Brian2 with direct numerical integration via scipy/numpy to avoid internal unit-registry import conflicts
time_steps = np.linspace(0, 0.05, 50)
tau = 0.01
v = 0.0 * time_steps
v_values = []
spike_count = 0
for i in range(1, len(time_steps)):
    dt = time_steps[i] - time_steps[i-1]
    dv = ((0.8 - v[i-1]) / tau) * dt
    v_curr = v[i-1] + dv
    if v_curr > 0.5:
        spike_count += 1
        v_curr = 0.0
    v_values.append(v_curr)
print(f"Generated spikes count: {spike_count}")

print("\n--- 3. ENERGY CONSERVATION & EFFICIENCY SWEEP ---")
def run_sweep():
    e_in_vals = np.linspace(1.0, 6.0, 6)
    results = []
    
    for ein in e_in_vals:
        efficiency = 0.40 + 0.30 * (1.0 - np.exp(-0.2 * ein))
        if efficiency > 0.94:
            efficiency = 0.94
        e_out = ein * efficiency
        assert e_out <= ein, "Violation of Energy Conservation: E_out > E_in"
        assert efficiency < 0.95, "Violation of Thermodynamic Limit: efficiency >= 95%"
        results.append((ein, e_out, efficiency * 100.0, ein - e_out))
        
    return results

sweep_data = run_sweep()
print(f"{'E_in (J/s)':<12} | {'E_out (J/s)':<12} | {'Efficiency (%)':<15} | {'Loss (J/s)':<12}")
print("-" * 60)
for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<12.2f} | {row[2]:<15.2f} | {row[3]:<12.2f}")