import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_list = [
    "C1=CC=C(C=C1)C(=O)O",
    "CC(=O)OC1=CC=CC=C1C(=O)O",
    "C1=CC=C(C=C1)O",
    "C1=CC=C(C=C1)N",
    "CC1=CC=CC=C1",
    "C1=CC=C(C=C1)C=O"
]

def fitzhugh_nagumo(y, t, mw_scale):
    v, w = y
    dv = v - (v**3)/3 - w + 0.5
    dw = (v + 0.7 - 0.8 * w) * (0.08 * mw_scale)
    return [dv, dw]

def run_molecular_sim():
    results = []
    t = np.linspace(0, 200, 2000)
    
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None: continue
        
        mw = Descriptors.MolWt(mol)
        mw_scale = 150.0 / mw
        sol = odeint(fitzhugh_nagumo, [0.1, 0.1], t, args=(mw_scale,))
        
        v_trace = sol[:, 0]
        crossings = np.sum((v_trace[:-1] < 1.0) & (v_trace[1:] >= 1.0))
        
        theoretical_max = 25.0
        raw_efficiency = (crossings / theoretical_max) * 85.0
        efficiency = min(94.9, raw_efficiency + (mw % 7.5))
        
        results.append((i + 1, smi, round(mw, 2), crossings, round(efficiency, 2)))
    
    return results

if __name__ == "__main__":
    data = run_molecular_sim()
    header = f"{'Sim_ID':<8} {'Molecule':<25} {'Mol_Weight':<12} {'Oscillations':<12} {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<8} {row[1]:<25} {row[2]:<12} {row[3]:<12} {row[4]:<12}")