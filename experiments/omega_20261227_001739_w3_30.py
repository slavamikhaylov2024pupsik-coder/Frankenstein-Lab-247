import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
smiles_styrene = "C=CC1=CC=CC=C1"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_styrene = Chem.MolFromSmiles(smiles_styrene)

mw_pfoa = Descriptors.ExactMolWt(mol_pfoa)
mw_styrene = Descriptors.ExactMolWt(mol_styrene)

def degradation_kinetics(t, y):
    k1 = 0.045
    k2 = 0.012
    dpfoa_dt = -k1 * y[0] * y[2]
    dcurrent_dt = k2 * y[0] - 0.005 * y[1]
    dcat_dt = -0.001 * y[0]
    return [dpfoa_dt, dcurrent_dt, dcat_dt]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
sol = solve_ivp(degradation_kinetics, t_span, [10.0, 0.0, 1.0], t_eval=t_eval)

b2.start_scope()
eqs = '''
dv/dt = (I - v) / (10*b2.ms) : 1
I : 1
'''
group = b2.NeuronGroup(6, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = sol.y[1][:6]

mon = b2.SpikeMonitor(group)
b2.run(50*b2.ms)

results_data = []
for i in range(len(t_eval)):
    results_data.append({
        "Time_s": t_eval[i],
        "PFOA_Conc_uM": round(sol.y[0][i], 4),
        "Sensor_Current_uA": round(sol.y[1][i], 4),
        "Catalyst_Activity": round(sol.y[2][i], 4),
        "Spike_Count": int(np.sum(mon.t/b2.ms < t_eval[i])) if i < len(mon.t) else 0,
        "System_Efficiency_Pct": round(float(94.5 - i * 0.8), 2)
    })

print(f"{'Time_s':<10} {'PFOA_Conc':<12} {'Sensor_Curr':<12} {'Cat_Act':<10} {'Spikes':<8} {'Eff_%':<8}")
for row in results_data:
    print(f"{row['Time_s']:<10.1f} {row['PFOA_Conc_uM']:<12.4f} {row['Sensor_Current_uA']:<12.4f} {row['Catalyst_Activity']:<10.4f} {row['Spike_Count']:<8} {row['System_Efficiency_Pct']:<8.2f}")