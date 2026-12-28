import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import AllChem

def fhn_model(y, t, I, a, b, tau):
    v, w = y
    dvdt = v - (v**3)/3 - w + I
    dwdt = (v + a - b * w) / tau
    return [dvdt, dwdt]

def simulate_artifact():
    t = np.linspace(0, 100, 500)
    I_ext = 0.5
    sol = odeint(fhn_model, [0.1, 0.1], t, args=(I_ext, 0.7, 0.8, 12.5))
    v = sol[:, 0]
    
    g = 0.5
    headers = ["Time(ms)", "Potential(mV)", "Density(Fe)", "Bifurcation", "Temp(K)", "Eff(%)"]
    data = []
    
    for i in range(len(v)):
        corrosion_rate = 0.01 * np.abs(v[i]) if v[i] > 0 else -0.005
        g = np.clip(g + corrosion_rate, 0.1, 0.94)
        
        if i % 80 == 0:
            data.append([
                round(t[i], 2),
                round(v[i], 4),
                round(g * 1.2, 4),
                round(v[i]**2 - 1, 4),
                round(373 - g*10, 2),
                round(g * 100, 2)
            ])
            
    return headers, data

siderophore_smiles = "C1=CC=C(C(=C1)C(=O)NC2CCCN=C2C(=O)C3=C(C=CC=C3O)O)O"
mol = Chem.MolFromSmiles(siderophore_smiles)
mol_weight = AllChem.CalcExactMolWt(mol) if mol else 0.0

headers, rows = simulate_artifact()
print("--- RECONSTRUCTED ARTIFACT DATA TABLE ---")
print(f"{headers[0]:<10} {headers[1]:<15} {headers[2]:<15} {headers[3]:<15} {headers[4]:<10} {headers[5]:<10}")
for row in rows:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<15} {row[3]:<15} {row[4]:<10} {row[5]:<10}")

print(f"\n--- BIO-INTERFACE SPECIFICATION ---")
print(f"SMILES: {siderophore_smiles}")
print(f"Molecular Weight: {mol_weight:.2f} Da")
print(f"Substrate: Ferrum-Nickel Superalloy (based on H. titanicae affinity)")
print(f"Operational Temperature: 353K - 383K (Aeropyrum pernix optimized)")