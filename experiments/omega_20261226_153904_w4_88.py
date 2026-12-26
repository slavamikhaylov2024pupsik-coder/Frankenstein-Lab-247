import numpy as np
from rdkit import Chem
from scipy import integrate

polymer_smiles = "SSCC(=O)OCC"
mol = Chem.MolFromSmiles(polymer_smiles)

def cycle_efficiency(temp_c):
    t_abs = temp_c + 273.15
    base_eff = 1 - (300 / t_abs)
    loss = 0.05 + (temp_c * 0.0002) 
    return (base_eff * (1 - loss)) * 100

temps = np.linspace(350, 500, 6)
effs = [cycle_efficiency(t) for t in temps]

print(f"{'Temp_K':<15} | {'Efficiency_Percent':<20}")
print("-" * 38)
for t, e in zip(temps + 273.15, effs):
    print(f"{t:<15.2f} | {e:<20.2f}")

def neuron_dynamics(v, t, I):
    return I - v

v0 = 0.0
t_span = np.linspace(0, 0.05, 5)
v_sol = integrate.odeint(neuron_dynamics, v0, t_span, args=(1.2,))