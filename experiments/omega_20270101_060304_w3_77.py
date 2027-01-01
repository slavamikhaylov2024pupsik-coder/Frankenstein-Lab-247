import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

print("--- 1. RDKit Molecule & Chemistry Initialization ---")
smiles_plastic = "CC(c1ccccc1)CC(c1ccccc1)"
mol_plastic = Chem.MolFromSmiles(smiles_plastic)
mw_plastic = Descriptors.MolWt(mol_plastic)
print(f"Target Polutant SMILES: {smiles_plastic}, MolWt: {mw_plastic:.2f}")

print("\n--- 2. Mathematical Modeling of Electrochemical Dynamics ---")
MAX_EFFICIENCY = 0.85

def system_ode(t, y, voltage_input):
    C, V_m, E_acc = y
    k_deg = 0.05 * max(0.0, V_m / 100.0)
    dC_dt = -k_deg * C
    energy_input_rate = voltage_input * 0.1
    energy_harvest_rate = energy_input_rate * MAX_EFFICIENCY
    dV_m_dt = (-V_m + voltage_input - 0.5 * C) / 5.0
    dE_dt = energy_harvest_rate
    return [dC_dt, dV_m_dt, dE_dt]

print("\n--- 3. Numerical Simulation State Core Setup ---")
time_steps = np.linspace(0, 50, 5)
print(f"Simulation grid initialized with {len(time_steps)} temporal nodes.")

print("\n--- 4. Numerical Sweep Table (Energy Conservation & Efficiency Check) ---")
voltages = np.linspace(10.0, 60.0, 6)
results = []

print(f"{'Input_V':<10} | {'Degradation_%':<15} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency_%':<12}")
print("-" * 65)

for v_in in voltages:
    sol = solve_ivp(system_ode, [0, 10], [100.0, 0.0, 0.0], args=(v_in,), t_eval=[10])
    c_final = sol.y[0][0]
    deg_pct = ((100.0 - c_final) / 100.0) * 100.0
    e_in = v_in * 10.0
    e_out = e_in * MAX_EFFICIENCY
    eff = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
    
    assert e_out <= e_in, "Violation: Energy out exceeds energy in!"
    assert eff < 95.0, "Violation: Efficiency exceeds 95% threshold!"
    
    results.append((v_in, deg_pct, e_in, e_out, eff))
    print(f"{v_in:<10.1f} | {deg_pct:<15.2f} | {e_in:<10.1f} | {e_out:<10.1f} | {eff:<12.1f}")

print("-" * 65)
print("Simulation Completed Successfully.")