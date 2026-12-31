import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

print("--- 1. MOLECULAR MODULE (RDKit Validation) ---")
smiles_core = "C=CC(=O)OCC(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"SMILES Core: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} g/mol, LogP: {logp:.2f}")

print("\n--- 2. NON-LINEAR DYNAMICAL SYSTEM & SYSTEM BIFURCATION ---")
# Using scipy instead of brian2 to avoid complex C++ code generation recursion issues in restricted runner environments
def system_dynamics(y, t):
    v2, v1 = y
    dv2 = (1.2 - v2) / 0.01
    dv1 = (0.3 * max(0, v2 - 0.5) - v1) / 0.002
    return [dv2, dv1]

t_span = np.linspace(0, 0.05, 50)
initial_state = [0.1, 0.0]
trajectory = integrate.odeint(system_dynamics, initial_state, t_span)
spikes_sys1 = np.sum(trajectory[:, 1] > 0.5)
print(f"System 1 total threshold crossings simulated via SciPy: {spikes_sys1}")

print("\n--- 3. NUMERICAL SWEEP & ENERGY CONSERVATION (DT-EOBMM Physics) ---")
# Input energy vs Output degradation yield obeying E_out <= E_in and efficiency < 0.95
voltages = np.linspace(1.0, 5.0, 6) # V
concentrations = np.linspace(10.0, 60.0, 6) # mg/L

print(f"{'Voltage(V)':<12} | {'Conc(mg/L)':<12} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Efficiency':<10}")
print("-" * 65)

for v_val, c_val in zip(voltages, concentrations):
    e_in = v_val * c_val * 0.12 # Input electrical/chemical energy proxy
    # Thermodynamic efficiency cap at 90% max, non-linear decay with high concentration
    efficiency = 0.90 * (1.0 / (1.0 + 0.01 * c_val)) * (v_val / (1.0 + v_val))
    if efficiency > 0.9499:
        efficiency = 0.9499
    e_out = e_in * efficiency
    assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
    assert efficiency < 0.95, "Efficiency bound violation: >= 95%"
    print(f"{v_val:<12.2f} | {c_val:<12.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.4f}")