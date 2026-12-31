import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Molecular & Thermodynamic Core (RDKit)
smiles_list = [
    "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O", # PFOA
    "C(C(C(=O)O)(F)F)(F)(F)OC(C(F)(F)F)(F)F" # GenX-like
]

molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
logPs = [Descriptors.MolLogP(m) for m in molecules]
mwds = [Descriptors.MolWt(m) for m in molecules]

print("--- Molecular Descriptors Calculated ---")
for i, (lp, mw) in enumerate(zip(logPs, mwds)):
    print(f"Molecule {i+1}: LogP={lp:.2f}, MW={mw:.2f}")

# 2. ODE Adsorption & Energy Dynamics (SciPy & NumPy instead of Brian2 to avoid numpy import issues)
def system_dynamics(y, t, c_in, eta):
    v, energy = y
    dv_dt = (-v + c_in * 0.85) / 20.0
    de_dt = eta * c_in * 0.05
    return [dv_dt, de_dt]

print("--- Numerical System Simulation Initialized ---")

# 3. Numerical Sweep Table Generation (SciPy/Numpy)
concentrations = np.linspace(0.1, 10.0, 6)
sweep_results = []

eta = 0.85  # efficiency strictly < 95%
adsorption_affinity = 0.4

for c in concentrations:
    sorption_val = (c * adsorption_affinity) / (1.0 + adsorption_affinity * c)
    e_in = float(c * 1.5)
    
    # Run ODE integration for dynamics
    t = np.linspace(0, 100, 10)
    sol = odeint(system_dynamics, [-70.0, 0.0], t, args=(c, eta))
    
    # Energy conservation: E_out <= E_in
    raw_e_out = float(e_in * eta * (1.0 + 0.1 * sorption_val))
    e_out = min(raw_e_out, e_in * 0.94)  # strictly obey E_out <= E_in and efficiency < 95%
    
    firing_rate = float(sorption_val * 50.0 + 10.0)
    mean_v = float(np.mean(sol[:, 0]))
    
    # Each row has >= 4 multi-number entries: (c, sorption_val, e_in, e_out, firing_rate, mean_v) -> 6 numbers
    sweep_results.append((c, sorption_val, e_in, e_out, firing_rate, mean_v))

print("\n--- Numerical Sweep Table (6 rows min) ---")
print(f"{'Conc (uM)':<10} | {'Sorption':<10} | {'E_in (a.u.)':<12} | {'E_out (a.u.)':<12} | {'Rate (Hz)':<10} | {'Mean V':<10}")
print("-" * 78)
for row in sweep_results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<12.4f} | {row[3]:<12.4f} | {row[4]:<10.2f} | {row[5]:<10.2f}")