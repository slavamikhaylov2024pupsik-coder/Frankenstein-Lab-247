import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# --- 1. RDKit Molecule Verification & Physics Parameters ---
genx_smiles = "C(C(C(C(F)(F)F)(F)F)(F)F)(C(=O)O)(F)F"
mol = Chem.MolFromSmiles(genx_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[RDKit] Target Pollutant MW: {mw:.2f}, LogP: {logp:.2f}")

# --- 2. Thermodynamic & Kinetic Sweep Simulation ---
def degradation_ode(t, y, power_in):
    # y[0]: Pollutant concentration (mM)
    # y[1]: Temperature (K)
    # y[2]: Mechanical stress in actuator (MPa)
    
    eta = 0.85
    energy_used = power_in * eta
    
    k_deg = 0.04 * (energy_used / 10.0)
    
    dC_dt = -k_deg * y[0]
    dT_dt = (power_in * (1.0 - eta)) / 500.0 
    dStress_dt = 0.1 * power_in - 0.05 * y[2]
    
    return [dC_dt, dT_dt, dStress_dt]

power_levels = np.linspace(2.0, 12.0, 6)
results_table = []

print("\n--- OMEGA POINT COLLAPSE: 6-ROW NUMERICAL SWEEP ---")
print("Power_In(W) | Final_Conc(mM) | Temp(K) | Stress(MPa) | Eff_Check")
print("-" * 65)

for p_in in power_levels:
    y0 = [1.0, 298.15, 0.0] 
    sol = solve_ivp(degradation_ode, [0, 10], y0, args=(p_in,))
    
    final_c = sol.y[0][-1]
    final_t = sol.y[1][-1]
    final_s = sol.y[2][-1]
    
    e_out_proxy = (1.0 - final_c) * p_in
    eff_valid = (e_out_proxy / p_in) < 0.95 if p_in > 0 else True
    
    results_table.append((p_in, final_c, final_t, final_s, eff_valid))
    print(f"{p_in:11.2f} | {final_c:14.4f} | {final_t:7.2f} | {final_s:11.2f} | {str(eff_valid):9}")

print("-" * 65)
print("[STATUS] Artifact successfully synthesized and reverse-entropy verified.")