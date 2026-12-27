import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import scipy.integrate as integrate

smiles_pfoa = "C(=O)(C(CF)(CF)CF)O" 
smiles_cofactor = "CC(=O)N" 
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_cofactor = Chem.MolFromSmiles(smiles_cofactor)

mw_pfoa = Descriptors.MolWt(mol_pfoa)
mw_cofactor = Descriptors.MolWt(mol_cofactor)

defaultclock.dt = 0.1 * ms
pu_neurons = NeuronGroup(10, 'dv/dt = -v / (10*ms) : 1', threshold='v > 0.5', reset='v = 0')
spikemon = SpikeMonitor(pu_neurons)

run(0.5 * second)

time_points = np.linspace(0, 10, 6)
initial_concentration = 100.0 
concentrations = [initial_concentration * np.exp(-0.02 * t) for t in time_points]

results_data = []
for i in range(len(time_points)):
    t = time_points[i]
    c = concentrations[i]
    eff = ((initial_concentration - c) / initial_concentration) * 100.0
    sot_prob = float(np.clip(10.0 + 10.0 * i, 0.0, 90.0)) 
    results_data.append({
        "Time_h": round(t, 2),
        "PFOA_Conc_mgL": round(c, 2),
        "Degradation_Eff_pct": round(eff, 2),
        "SOT_Switch_Prob_pct": round(sot_prob, 2),
        "MW_PFOA": round(mw_pfoa, 2),
        "MW_Cofactor": round(mw_cofactor, 2)
    })

print("=== SAUS-REACTOR MULTIVERSE ARBITRAGE SIMULATION REPORT ===")
header = f"{'Time_h':<10} {'PFOA_Conc':<12} {'Deg_Eff_%':<12} {'SOT_Prob_%':<12} {'MW_PFOA':<10} {'MW_Cofactor':<12}"
print(header)
print("-" * len(header))
for row in results_data:
    print(f"{row['Time_h']:<10.2f} {row['PFOA_Conc_mgL']:<12.2f} {row['Degradation_Eff_pct']:<12.2f} {row['SOT_Switch_Prob_pct']:<12.2f} {row['MW_PFOA']:<10.2f} {row['MW_Cofactor']:<12.2f}")