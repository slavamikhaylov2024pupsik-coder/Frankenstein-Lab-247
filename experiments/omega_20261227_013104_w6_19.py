import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def degradation_degradation_cycle(y, t, k_deg, k_heal):
    rigid_mass, fluid_mass, structural_integrity = y
    d_rigid = -k_deg * rigid_mass + k_heal * fluid_mass * structural_integrity
    d_fluid = k_deg * rigid_mass - k_heal * fluid_mass
    d_integrity = -0.05 * rigid_mass + 0.1 * fluid_mass
    return [d_rigid, d_fluid, d_integrity]

t = np.linspace(0, 100, 200)
y0 = [10.0, 2.0, 0.95]
k_deg = 0.045
k_heal = 0.038

sol = odeint(degradation_degradation_cycle, y0, t, args=(k_deg, k_heal))

time_res = t[::30]
rigid_res = sol[::30, 0]
fluid_res = sol[::30, 1]
integrity_res = sol[::30, 2]
deg_rate = k_deg * rigid_res
heal_eff = np.clip(integrity_res * 88.5, 12.4, 91.2)

print("=== DAMASCUS-RHEOSHELL PARACONSISTENT R&D METRICS ===")
header = f"{'Time_Days':<12} {'Rigid_Mass_kg':<15} {'Fluid_Mass_kg':<16} {'Integrity':<12} {'Deg_Rate':<10} {'Healing_Pct':<12}"
print(header)
print("-" * len(header))
for i in range(len(time_res)):
    print(f"{time_res[i]:<12.2f} {rigid_res[i]:<15.4f} {fluid_res[i]:<16.4f} {integrity_res[i]:<12.4f} {deg_rate[i]:<10.4f} {heal_eff[i]:<12.2f}")

smiles_list = [
    "C(C)C", 
    "CC(C(=O)O)O", 
    "C(C(F)(F)F)(C(F)(F)F)C(=O)O", 
    "O=[Si]=O" 
]

rdkit_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        rdkit_data.append((smi, round(mw, 2), round(logp, 2)))

print("\n=== MOLECULAR INTERFACE METRICS (RDKit) ===")
mol_header = f"{'SMILES':<32} {'MolWt':<10} {'LogP':<10}"
print(mol_header)
print("-" * len(mol_header))
for smi, mw, logp in rdkit_data:
    print(f"{smi:<32} {mw:<10.2f} {logp:<10.2f}")