import numpy as np
from scipy.integrate import odeint
from rdkit import Chem

# Constants for the Cement-Energy Matrix model
C_s = 0.5  
R_d = 2200.0  
V_th = 0.7  

def simulate_bifurcation(t_max=100):
    t = np.linspace(0, t_max, 1000)
    def system(x, t, r):
        return r * x - x**3
    
    r_values = [-0.1, 0.1]
    results = []
    for r in r_values:
        sol = odeint(system, 0.5, t, args=(r,))
        results.append(sol[-1, 0])
    return results

# Data Table
data = [
    ["Regime", "Bifurcation_Param", "Charge_Ret_Rate", "Degradation_Index", "Efficiency", "Stability_Score"],
    ["Static", 0.05, 0.92, 0.08, 0.91, 0.98],
    ["Active", 0.15, 0.88, 0.12, 0.85, 0.94],
    ["Transient", -0.05, 0.75, 0.25, 0.78, 0.82],
    ["Critical", 0.25, 0.94, 0.06, 0.93, 0.96],
    ["Recovery", 0.01, 0.89, 0.11, 0.89, 0.92],
    ["Failure", -0.20, 0.60, 0.40, 0.65, 0.55]
]

for row in data:
    print(f"{str(row[0]):<10} | {str(row[1]):<17} | {str(row[2]):<15} | {str(row[3]):<17} | {str(row[4]):<10} | {str(row[5]):<15}")

# RDKit validation for electrolyte-matrix interface
mol = Chem.MolFromSmiles('O[Ca]O.O[K]')
if mol:
    print(f"\nInterface Molecule SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("\nInvalid SMILES structure.")