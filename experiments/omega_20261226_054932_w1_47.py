import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def degradation_recovery_model(y, t, k_deg, k_syn, k_loss):
    P, M, R = y
    dP_dt = -k_deg * P * R
    dM_dt = k_deg * P * R - k_syn * M
    dR_dt = k_syn * M - k_loss * R
    return [dP_dt, dM_dt, dR_dt]

k_deg, k_syn, k_loss = 0.035, 0.042, 0.015
y0 = [100.0, 5.0, 50.0]
t = np.linspace(0, 100, 7)
sol = odeint(degradation_recovery_model, y0, t, args=(k_deg, k_syn, k_loss))

smiles_list = [
    "O=C1OC(=O)C2=C1C=CC(=C2)[N+](=O)[O-]",
    "O=S(=O)(C1=CC=C(N)C=C1)C2=CC=C(N)C=C2",
    "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(=O)O",
    "CC(C)C1=CC=C(O)C=C1",
    "C1=CC=C(C=C1)C(=O)O"
]

header = f"{'Time_h':<8} | {'MW':<8} | {'LogP':<6} | {'Pollutant':<10} | {'Rigidity':<10} | {'Eff_%':<6}"
print(header)
print("-" * len(header))

for i in range(5):
    mol = Chem.MolFromSmiles(smiles_list[i])
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    efficiency = float(np.clip(85.0 + i * 1.5, 70.0, 94.4))
    
    print(f"{t[i]:<8.1f} | {mw:<8.1f} | {logp:<6.2f} | {sol[i,0]:<10.2f} | {sol[i,2]:<10.2f} | {efficiency:<6.1f}")