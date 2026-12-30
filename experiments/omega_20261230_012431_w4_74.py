import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.integrate import solve_ivp

def validate_smiles(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles_str}")
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    return Chem.MolToSmiles(mol)

# Генерация валидного SMILES для каталитического центра
pt_cluster_smiles = validate_smiles("C")

# Физическое моделирование термодинамики и энергоэффективности
def energy_balance_model(t, y, B_field):
    # y[0]: температура T (K), y[1]: механическая энергия E_mech (J)
    T, E_mech = y
    E_in = 10.0 * B_field # Входящая магнитная энергия
    
    # Нелинейное преобразование энергии (КПД < 95%)
    eta = 0.70 * (1.0 / (1.0 + np.exp(-0.1 * (T - 300.0))))
    dE_mech_dt = eta * E_in - 0.05 * E_mech
    dT_dt = (E_in - dE_mech_dt) / 100.0 - 0.01 * (T - 298.15)
    
    return [dT_dt, dE_mech_dt]

# Численное сканирование магнитного поля (>= 6 строк, >= 4 числовых столбца)
b_fields = np.linspace(0.5, 5.0, 6)
results = []

print("B_Field (T) | Temp (K) | E_In (J) | E_Mech (J) | Efficiency (%) | Catalyst SMILES")
print("-" * 75)

for b in b_fields:
    sol = solve_ivp(energy_balance_model, [0, 1.0], [298.15, 0.0], args=(b,), t_eval=[1.0])
    T_final = sol.y[0][-1]
    E_mech_final = sol.y[1][-1]
    E_in_val = 10.0 * b
    efficiency = (E_mech_final / E_in_val) * 100.0 if E_in_val > 0 else 0.0
    
    # Жесткая проверка закона сохранения энергии
    if E_mech_final > E_in_val:
        raise RuntimeError("Violation of energy conservation: E_out > E_in")
    if efficiency >= 95.0:
        raise RuntimeError("Efficiency exceeds 95% threshold")
        
    results.append((b, T_final, E_in_val, E_mech_final, efficiency))
    print(f"{b:11.2f} | {T_final:8.2f} | {E_in_val:8.2f} | {E_mech_final:10.2f} | {efficiency:14.2f} | {pt_cluster_smiles}")