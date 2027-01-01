import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import time

# Constants
K_BOLTZMANN = 1.380649e-23 # J/K
T_BASE = 373.15 # Activation temperature (K)
MAX_EFFICIENCY = 0.88 # Efficiency < 95%

def compute_metabolic_energy(temperature_kelvin, substrate_conc):
    activation_energy = 75000.0 # J/mol
    R_gas = 8.314
    rate_constant = np.exp(-activation_energy / (R_gas * temperature_kelvin))
    e_in = substrate_conc * 12.0 # Joules per mole of substrate
    e_out = e_in * rate_constant * MAX_EFFICIENCY
    return min(e_out, e_in * MAX_EFFICIENCY)

# 1. Generate polymer carrier
polymer_smiles = "c1cc(O)c(cc1)C(=O)Nc2ccc(cc2)NC(=O)c3ccc(O)cc3"
mol = Chem.MolFromSmiles(polymer_smiles)
mol_weight = Descriptors.ExactMolWt(mol)
log_p = Descriptors.MolLogP(mol)

# 2. Numerical Simulation using SciPy
def system_ode(t, y, temp):
    v, e_input = y
    dv_dt = (-v + e_input - 2.0 * np.sin(t / 0.01)) / 0.02
    de_input_dt = -e_input / 0.005
    return [dv_dt, de_input_dt]

print("Row | Temp (K) | Substrate (mM) | E_In (J) | E_Out (J) | Efficiency (%) | Activity")
print("-" * 75)

temperatures = [350.0, 360.0, 370.0, 380.0, 390.0, 400.0, 410.0]
results = []

for idx, temp in enumerate(temperatures):
    sub_conc = 1.0 + idx * 0.2
    e_in = sub_conc * 10.0
    e_out = compute_metabolic_energy(temp, sub_conc)
    efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
    
    # Run ODE integration step
    sol = integrate.solve_ivp(system_ode, [0, 0.05], [0.1, 1.0], args=(temp,))
    activity_metric = float(np.sum(sol.y[0] > 0.5))
    
    results.append((idx + 1, temp, sub_conc, e_in, e_out, efficiency, activity_metric))
    print(f"{idx + 1:3d} | {temp:8.1f} | {sub_conc:14.2f} | {e_in:8.2f} | {e_out:9.4f} | {efficiency:14.2f} | {activity_metric:10.1f}")

# Energy conservation and efficiency validation
for row in results:
    assert row[4] <= row[3], "Energy conservation violated: E_out > E_in!"
    assert row[5] < 95.0, "Efficiency constraint violated: efficiency >= 95%!"

print("-" * 75)
print(f"Assembly status: SUCCESS. Polymer weight: {mol_weight:.2f} Da, LogP: {log_p:.2f}")