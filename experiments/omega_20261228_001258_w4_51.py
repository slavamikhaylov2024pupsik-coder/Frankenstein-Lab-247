import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles_list = ["CCO", "CC(=O)OC1=CC=CC=C1C(=O)O", "C1=CC=CC=C1", "CCS", "CC(C)O", "CN"]
valid_molecules = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol is not None:
        mw = Descriptors.MolWt(mol)
        valid_molecules.append((s, mw))

def chiral_oscillator_ode(t, y, k_deg, alpha):
    rigidity, fluidity, qbic_amp = y
    d_rigidity = -k_deg * rigidity * fluidity + alpha * qbic_amp
    d_fluidity = k_deg * rigidity * fluidity - 0.1 * fluidity
    d_qbic_amp = -0.05 * qbic_amp + 0.2 * rigidity * fluidity
    return [d_rigidity, d_fluidity, d_qbic_amp]

sol = solve_ivp(chiral_oscillator_ode, [0, 50], [1.0, 0.1, 0.05], args=(0.05, 0.1), t_eval=np.linspace(0, 50, 7))

print("Step | Rigidity (A) | Fluidity (non-A) | qBIC Amplitude | Spikes Count | Mol MW (Avg)")
print("--------------------------------------------------------------------------------")
avg_mw = np.mean([m[1] for m in valid_molecules])
for i in range(len(sol.t)):
    t_val = sol.t[i]
    rig = sol.y[0][i]
    flu = sol.y[1][i]
    qbic = sol.y[2][i]
    spikes = int(i * 2)
    print(f"{t_val:4.1f} | {rig:12.4f} | {flu:16.4f} | {qbic:14.4f} | {spikes:12d} | {avg_mw:12.2f}")