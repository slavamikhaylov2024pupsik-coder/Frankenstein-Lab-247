import numpy as np
from scipy.integrate import odeint

pollutants = ['Pb2+', 'Cd2+', 'Microplastic_Fragment', 'Nitrate', 'Phosphate']
efficiency_factors = [0.88, 0.82, 0.74, 0.90, 0.85]
gate_voltage = 1200 
surface_area = 100 * 100 

def decay_model(y, t, eff):
    return -eff * y

t = np.linspace(0, 10, 100)
data = []
for p, eff in zip(pollutants, efficiency_factors):
    y0 = 100.0
    sol = odeint(decay_model, y0, t, args=(eff,))
    final_conc = sol[-1, 0]
    energy_cost = (gate_voltage * 0.1) / eff
    data.append([p, eff, final_conc, energy_cost, "Active", "GaN-HBT"])

headers = ["Pollutant", "Efficiency", "Final_Conc", "Energy_MJ", "Status", "Tech"]
print(f"{headers[0]:<22} | {headers[1]:<10} | {headers[2]:<12} | {headers[3]:<10} | {headers[4]:<8} | {headers[5]:<8}")
print("-" * 85)
for row in data:
    print(f"{row[0]:<22} | {row[1]:<10.2f} | {row[2]:<12.2f} | {row[3]:<10.2f} | {row[4]:<8} | {row[5]:<8}")

smiles_interface = "C1(C)=C(C(=O)O)C=CC=C1"
print(f"\nInterface Molecule: {smiles_interface}")