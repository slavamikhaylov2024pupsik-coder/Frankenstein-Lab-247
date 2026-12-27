import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import pandas as pd

# 1. RDKit: Анализ молекул деградации (PFOA и GenX)
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
smiles_genx = "C(C(=O)O)(F)(F)OC(C(F)(F)F)(F)F"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_genx = Chem.MolFromSmiles(smiles_genx)

mw_pfoa = Descriptors.MolWt(mol_pfoa)
mw_genx = Descriptors.MolWt(mol_genx)
logp_pfoa = Descriptors.MolLogP(mol_pfoa)
logp_genx = Descriptors.MolLogP(mol_genx)

# 2. Физико-химическая модель цикла (A & non-A): Уравнения деградации и реологического перехода
def reactor_dynamics(t, y):
    poly_rigid, biomass_fluid, pfoa_conc = y
    
    k_deg = 0.045
    yield_coeff = 0.35
    k_tox = 0.028
    
    d_poly = -k_deg * poly_rigid * (biomass_fluid / (1.0 + biomass_fluid))
    d_biomass = -yield_coeff * d_poly - 0.015 * biomass_fluid
    d_pfoa = -k_tox * biomass_fluid * (pfoa_conc / (10.0 + pfoa_conc))
    
    return [d_poly, d_biomass, d_pfoa]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
y0 = [50.0, 5.0, 25.0]
sol = solve_ivp(reactor_dynamics, t_span, y0, t_eval=t_eval)

# 3. Brian2: Спайковая нейронная сеть управления насосами ATHM
defaultclock.dt = 0.1 * ms
eqs = '''
dV/dt = (I_input - V) / (10*ms) : 1
I_input : 1
'''
group = NeuronGroup(3, eqs, threshold='V > 0.8', reset='V = 0', method='exact')
group.V = 'rand() * 0.5'
group.I_input = [1.2, 0.9, 1.5]
mon = StateMonitor(group, 'V', record=True)
spk = SpikeMonitor(group)
run(100 * ms)

# 4. Формирование табличного отчета
efficiency_data = []
for i, time_val in enumerate(sol.t):
    r_phase = sol.y[0][i]
    f_phase = sol.y[1][i]
    tox_val = sol.y[2][i]
    eff = min(92.5, max(10.0, 100.0 * (1.0 - tox_val / 25.0)))
    efficiency_data.append({
        "Time_h": round(time_val, 2),
        "Rigid_Phase_A_gL": round(r_phase, 2),
        "Fluid_Phase_nonA_gL": round(f_phase, 2),
        "PFOA_mgL": round(tox_val, 2),
        "Degradation_Efficiency_pct": round(eff, 2),
        "Active_Spikes": int(len(spk.t))
    })

df_report = pd.DataFrame(efficiency_data)
print(df_report.to_string(index=False))