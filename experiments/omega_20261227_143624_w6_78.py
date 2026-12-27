import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

def calculate_efficiency(strain_val, cooling_rate):
    base_eff = 0.94
    loss = (strain_val * 0.02) + (np.log1p(cooling_rate) * 0.01)
    return base_eff - loss

data = []
for s in [0.01, 0.05, 0.1, 0.15, 0.2, 0.25]:
    eff = calculate_efficiency(s, 10.5)
    data.append((s, 10.5, round(eff, 4)))

print(f"{'Strain':<10} | {'Cooling_Rate':<15} | {'Efficiency':<10}")
print("-" * 43)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15} | {row[2]:<10}")

mol = Chem.MolFromSmiles("[Cu][Zr]")
print(f"\nSMILES Descriptor: {Chem.MolToSmiles(mol)}")

def model(y, t):
    dydt = -0.5 * y
    return dydt

t = np.linspace(0, 1, 5)
y0 = [1.0]
sol = odeint(model, y0, t)
print(f"\nScipy ODE Integration Result: {sol.flatten()}")