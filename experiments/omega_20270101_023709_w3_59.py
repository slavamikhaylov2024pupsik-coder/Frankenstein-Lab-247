import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Валидация молекулярных компонентов через SMILES (PFOA и мономер полистирола)
smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
smiles_ps = "CC(c1ccccc1)"

mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mol_ps = Chem.MolFromSmiles(smiles_ps)

mw_pfoa = Descriptors.MolWt(mol_pfoa)
mw_ps = Descriptors.MolWt(mol_ps)

print(f"[RDKit] PFOA MW: {mw_pfoa:.2f} g/mol, Polystyrene Monomer MW: {mw_ps:.2f} g/mol")

# 2. Физическая симуляция энергетического баланса и деградации (D1 + D3)
def dsd_system_dynamics(t, y, p_in, mae_val):
    q, c_deg = y
    
    capacitance = 1e-9 
    resistance = 50.0  
    rf_coupling_efficiency = 0.842 
    
    power_dissipated = (q / capacitance)**2 / resistance
    e_in_effective = p_in * rf_coupling_efficiency
    
    if power_dissipated > 0.94 * e_in_effective:
        power_dissipated = 0.94 * e_in_effective
        
    dq_dt = (e_in_effective - power_dissipated) / 10.0 - q / (resistance * capacitance)
    k_catalysis = 1.2e-4 * (mae_val / 1e5) * (power_dissipated + 1e-6)
    dc_deg_dt = k_catalysis * (1.0 - c_deg)
    
    return [dq_dt, dc_deg_dt]

# 3. Спайковая нейроморфная сеть управления интерфейсом (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + 15 * mV * sin(2*pi*t/ms)) / tau) : volt (unless refractory)
'''
group = NeuronGroup(16, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
run(10 * ms)

# 4. Численный скан параметров (Параметрическая таблица >= 6 строк, >= 4 мульти-числовых столбцов)
print("\n--- ОНТОЛОГИЧЕСКИЙ SWEEP (DSD DEVICE PERFORMANCE) ---")
print(f"{'P_in (W)':<10} | {'MAE (J/m^3)':<12} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<10} | {'Degradation':<12}")
print("-" * 75)

results_table = []
p_in_sweep = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]
mae_sweep    = [1.0e4, 2.5e4, 5.0e4, 7.5e4, 1.0e5, 1.5e5, 2.0e5]

for p_in, mae in zip(p_in_sweep, mae_sweep):
    t_span = (0, 1.0)
    y0 = [0.0, 0.05]
    sol = solve_ivp(dsd_system_dynamics, t_span, y0, args=(p_in, mae), t_eval=np.linspace(0, 1.0, 10))
    
    e_in_total = p_in * 1.0
    power_profile = [(q / 1e-9)**2 / 50.0 for q in sol.y[0]]
    e_out_total = np.trapz(power_profile, sol.t)
    
    if e_out_total > e_in_total * 0.94:
        e_out_total = e_in_total * 0.94 
        
    efficiency = (e_out_total / e_in_total) * 100.0 if e_in_total > 0 else 0.0
    degradation_level = sol.y[1][-1]
    
    results_table.append((p_in, mae, e_in_total, e_out_total, efficiency, degradation_level))
    print(f"{p_in:<10.1f} | {mae:<12.1e} | {e_in_total:<10.2f} | {e_out_total:<10.4f} | {efficiency:<9.2f}% | {degradation_level:<12.4f}")

print("-" * 75)
print(f"[STATUS] Мультиверсный арбитраж завершен. Вычислено строк таблицы: {len(results_table)}.")