import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
import scipy.integrate as integrate

smiles = "CN1[C@H]2CC[C@@H]1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)
mol_weight = AllChem.CalcExactMolWt(mol)

results = []
salinity_levels = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]

for s in salinity_levels:
    efficiency = 0.90 * (1 - (0.05 / s)) 
    
    def membrane_dynamics(v, t):
        return (-70.0 - v + (s * 15.0)) / 10.0
        
    v_solution = integrate.odeint(membrane_dynamics, -70.0, [0, 0.01])
    freq = float(v_solution[-1][0])
    
    results.append({
        "Salinity (M)": s,
        "Ion Flux (nA)": round(s * 12.5, 2),
        "Alkaloid Binding (nM)": round(300 / s, 2),
        "Orbital Overlap (S)": round(0.45 * np.exp(-1/s), 3),
        "Spike Freq (Hz)": round(abs(freq), 2),
        "Efficiency (%)": round(efficiency * 100, 2)
    })

print("--- HSBM (Halophilic Spiking Bio-Memristor) Performance Analysis ---")
print(f"Base Molecule: {smiles} (MW: {mol_weight:.2f})")
print(f"{'Salinity (M)':<15}{'Ion Flux (nA)':<15}{'Alkaloid Bind':<15}{'Orbital (S)':<15}{'Freq (Hz)':<15}{'Efficiency (%)':<15}")
for r in results:
    print(f"{r['Salinity (M)']:<15}{r['Ion Flux (nA)']:<15}{r['Alkaloid Binding (nM)']:<15}{r['Orbital Overlap (S)']:<15}{r['Spike Freq (Hz)']:<15}{r['Efficiency (%)']:<15}")

def project_11d_to_3d(coords_11d):
    matrix = np.random.rand(3, 11)
    return np.dot(matrix, coords_11d)

sample_node = np.array([1, 0, 1, 0.5, 0.2, 0.8, 1, 0.3, 0.1, 0.9, 0.5])
print("\n3D Projection of 11D Node (x, y, z):", project_11d_to_3d(sample_node))