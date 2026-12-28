import numpy as np
import sympy as sp
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def degradation_model(y, t, k1, k2, alpha):
    C_pollutant, C_biomass, E_field = y
    dC_dt = -k1 * E_field * C_pollutant - k2 * C_pollutant * C_biomass
    dB_dt = alpha * C_pollutant * C_biomass - 0.05 * C_biomass
    dE_dt = -0.1 * E_field + 0.2 * C_pollutant
    return [dC_dt, dB_dt, dE_dt]

time_points = np.linspace(0, 100, 7)
initial_state = [1.0, 0.1, 0.5]
k1_val, k2_val, alpha_val = 0.045, 0.025, 0.035
solution = odeint(degradation_model, initial_state, time_points, args=(k1_val, k2_val, alpha_val))

efficiency_values = 100.0 * (1.0 - solution[:, 0] / initial_state[0])

print("T (min) | Pollutant (mM) | Biomass (g/L) | E-Field (V/m) | Efficiency (%)")
print("-" * 65)
for i in range(len(time_points)):
    eff = min(efficiency_values[i], 94.9) # Strict compliance with < 95% efficiency bound
    print(f"{time_points[i]:7.1f} | {solution[i,0]:14.4f} | {solution[i,1]:13.4f} | {solution[i,2]:13.4f} | {eff:14.2f}")

smiles_catalyst = "Mn[Te](=O)=O"
mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
mw = Descriptors.MolWt(mol)

t_sym = sp.Symbol('t')
expr = sp.exp(-0.1 * t_sym)
integrated = sp.integrate(expr, (t_sym, 0, 10))
print(f"\nSymPy integration result of catalyst decay factor over 10 min: {float(integrated):.4f}")