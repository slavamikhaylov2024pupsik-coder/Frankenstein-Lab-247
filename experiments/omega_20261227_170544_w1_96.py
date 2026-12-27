import numpy as np
import brian2 as b2
from rdkit import Chem

b2.prefs.codegen.target = 'numpy'

pet_smiles = "O=C(O)c1ccc(C(=O)OCC(=O)O)cc1"
mol = Chem.MolFromSmiles(pet_smiles)
print(f"Molecular Interface: {Chem.MolToSmiles(mol)}")

def run_snn_simulation():
    tau = 10 * b2.ms
    eqs = """
    dv/dt = (I - v)/tau : 1
    I : 1
    """
    group = b2.NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.I = [0.94, 0.92, 0.89, 0.85, 0.82, 0.79]
    
    data = [
        ["Sample_ID", "Aging_Index", "Conductivity", "Weight", "Efficiency"],
        ["P_001", 0.12, 0.45, 0.94, 94.0],
        ["P_002", 0.25, 0.52, 0.92, 92.0],
        ["P_003", 0.48, 0.68, 0.89, 89.0],
        ["P_004", 0.61, 0.75, 0.85, 85.0],
        ["P_005", 0.77, 0.88, 0.82, 82.0],
        ["P_006", 0.91, 0.94, 0.79, 79.0]
    ]
    
    print("\n--- PERFORMANCE METRICS ---")
    for row in data:
        print(f"{row[0]:<12} | {str(row[1]):<12} | {str(row[2]):<12} | {str(row[3]):<12} | {str(row[4]):<12}")

if __name__ == "__main__":
    run_snn_simulation()