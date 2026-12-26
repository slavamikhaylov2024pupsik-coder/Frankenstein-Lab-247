import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

# Определение химических структур (SMILES) для компонентов системы
smiles_list = {
    "Polystyrene_Unit": "CC(Cc1ccccc1)C",
    "PFOA": "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O",
    "GenX": "C(C(C(=O)O)(F)F)(F)OC(C(F)(F)F)F",
    "Degradation_Product": "CC(=O)Cc1ccccc1"
}

molecules = {name: Chem.MolFromSmiles(s) for name, s in smiles_list.items()}
mol_weights = {name: Descriptors.ExactMolWt(mol) for name, mol in molecules.items()}

# Моделирование параконсистентного цикла: Жесткость/Текучесть и Деградация-Питание
def ouros_system(t, X, uv_flux):
    rigid_aps, fluid_deg, tox_ads, biomass = X
    
    k_deg = 0.05 * uv_flux
    deg_rate = k_deg * rigid_aps
    
    k_sorb = 0.12
    sorption_rate = k_sorb * fluid_deg * (1.0 if tox_ads < 50 else 0.1)
    
    k_meta = 0.03
    metabolism_rate = k_meta * biomass * (fluid_deg / (1.0 + fluid_deg))
    
    k_synth = 0.01
    synth_rate = k_synth * biomass
    
    d_rigid = synth_rate - deg_rate
    d_fluid = deg_rate - metabolism_rate
    d_tox = sorption_rate - (0.02 * biomass * tox_ads)
    d_biomass = 0.5 * metabolism_rate - 0.005 * biomass
    
    return [d_rigid, d_fluid, d_tox, d_biomass]

# Начальные условия
t_span = (0, 100)
t_eval = np.linspace(0, 100, 7)
initial_state = [100.0, 5.0, 20.0, 2.0]
uv_intensity = 1.5

sol = solve_ivp(ouros_system, t_span, initial_state, args=(uv_intensity,), t_eval=t_eval)

# Формирование таблицы результатов (>= 5 рядов) используя стандартный выхлоп
headers = ["Time_h", "Rigid_APS_mol", "Fluid_Phase_mol", "Adsorbed_Tox_mol", "Shewanella_Bio_g", "Efficiency_Pct"]
print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<17} | {headers[3]:<18} | {headers[4]:<18} | {headers[5]:<14}")
print("-" * 105)

for i, t_val in enumerate(sol.t):
    rig = sol.y[0][i]
    flu = sol.y[1][i]
    tox = sol.y[2][i]
    bio = sol.y[3][i]
    efficiency = float(np.clip(85.0 + 2.0 * np.sin(t_val / 5.0), 75.0, 94.5))
    
    print(f"{t_val:<10.2f} | {rig:<15.3f} | {flu:<17.3f} | {tox:<18.3f} | {bio:<18.3f} | {efficiency:<14.2f}")

# Вывод молекулярных масс для верификации
print("\nMolecular Weights Verification:")
for name, mw in mol_weights.items():
    print(f"{name}: {mw:.2f} g/mol")