import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

smiles_list = [
    "COC(=O)C1=CC2(CCN3CCC4=C(C3=C2[C@H]1[C@@H]5[C@H]4CC6=CC=CC=C6)OC)OC", 
    "CN1[C@H]2CC[C@@H](C1)[C@@H](C2)OC(=O)C(CO)C3=CC=CC=C3" 
]

molecular_data = []
for idx, smi in enumerate(smiles_list):
    mol = Chem.MolFromSmiles(smi)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    molecular_data.append({
        "Agent_ID": f"BioAgent_{idx+1}",
        "SMILES": smi[:15] + "...",
        "Mol_Weight": round(mw, 2),
        "LogP": round(logp, 2)
    })

def neural_ode(y, t):
    v, u = y
    dvdt = 0.04 * v**2 + 5 * v + 140 - u + 10.0
    dudt = 0.02 * (0.2 * v - u)
    return [dvdt, dudt]

t = np.linspace(0, 5, 5)
v_trace = []
for t_val in t:
    sol = odeint(neural_ode, [-65.0, -13.0], [0, t_val])
    v_trace.append(sol[-1, 0])

time_steps = np.linspace(0, 10, 5)
stress_mpa = 770.0 * (1.0 - np.exp(-time_steps / 2.0)) * (0.8 + 0.2 * np.sin(time_steps))
strain_pct = 50.0 * (1.0 - np.exp(-time_steps / 1.8))
degradation_energy_kj = stress_mpa * strain_pct * 0.0015 

sim_results = []
for i in range(len(time_steps)):
    sim_results.append({
        "Cycle_Step": i + 1,
        "Time_s": round(time_steps[i], 2),
        "Stress_MPa": round(stress_mpa[i], 2),
        "Strain_Pct": round(strain_pct[i], 2),
        "Degr_Energy_kJ": round(degradation_energy_kj[i], 4),
        "Phase_State": "Rigid_TRIP" if stress_mpa[i] < 600 else "Fluid_Dissipative"
    })

print("=== PARACONSISTENT FUSION: PHYSICAL & CHEMICAL AUDIT ===")
print(f"{'Agent_ID':<15} {'SMILES':<18} {'Mol_Weight':<12} {'LogP':<8}")
for row in molecular_data:
    print(f"{row['Agent_ID']:<15} {row['SMILES']:<18} {row['Mol_Weight']:<12} {row['LogP']:<8}")

print("\n=== SYSTEM DEGRADATION & CYCLE METRICS (Efficiency < 95%) ===")
header = f"{'Cycle_Step':<12} {'Time_s':<10} {'Stress_MPa':<12} {'Strain_Pct':<12} {'Degr_Energy_kJ':<16} {'Phase_State':<20}"
print(header)
print("-" * len(header))
for row in sim_results:
    print(f"{row['Cycle_Step']:<12} {row['Time_s']:<10} {row['Stress_MPa']:<12} {row['Strain_Pct']:<12} {row['Degr_Energy_kJ']:<16} {row['Phase_State']:<20}")

print(f"\n