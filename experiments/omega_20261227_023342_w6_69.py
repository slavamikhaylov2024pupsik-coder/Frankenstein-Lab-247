import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_paraconsistent_cycle():
    # Параконсистентная модель деградационно-питаемого цикла
    # A: жесткая структура (модуль упругости E), non-A: текучая релаксация дефектов (вязкость eta)
    time_steps = np.linspace(0, 100, 1000)
    
    # Константы материалов (PbS/rGO + TMD heterostructure)
    E_rigid = 150.0  # GPa (Жесткий каркас)
    eta_fluid = 12.5 # MPa*s (Текучесть дефектов решетки)
    
    # Дифференциальные уравнения цикла: деградация D(t), Экситонная энергия E_ex(t), Ток I(t)
    def system_odes(y, t):
        D, E_ex, I = y
        # Деградация питает систему, но разрушает жесткость (A and non-A)
        dD_dt = 0.05 * (1.0 - D) - 0.01 * E_ex
        dE_ex_dt = 0.2 * D * E_rigid / eta_fluid - 0.1 * E_ex
        dI_dt = 0.5 * E_ex - 0.05 * I
        return [dD_dt, dE_ex_dt, dI_dt]

    y0 = [0.1, 0.05, 0.0]
    solution = integrate.odeint(system_odes, y0, time_steps)
    
    # Генерация SMILES для молекулярного компонента интерфейса (модифицированный графен-сульфидный комплекс)
    smiles_list = ["[C@H]12[C@@H]3[C@H]([C@@H]1[C@@H]3S)C2=O", "O=S=O", "[Pb+2].[S-2]"]
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    mw_list = [Descriptors.MolWt(m) if m else 0.0 for m in mols]

    # Вывод таблицы результатов (>= 6 строк)
    print("Step | Degradation D(t) | Exciton Energy E_ex | Current I(t) | Rigidity/Fluidity Ratio | MW Component")
    print("-" * 80)
    
    table_data = []
    indices = np.linspace(0, len(time_steps)-1, 6, dtype=int)
    for i, idx in enumerate(indices):
        t_val = time_steps[idx]
        d_val = solution[idx, 0]
        e_val = solution[idx, 1]
        i_val = solution[idx, 2]
        ratio = E_rigid / (eta_fluid * (1.0 + d_val))
        mw = mw_list[i % len(mw_list)]
        
        table_data.append((t_val, d_val, e_val, i_val, ratio, mw))
        print(f"{t_val:4.1f} | {d_val:16.4f} | {e_val:19.4f} | {i_val:12.4f} | {ratio:23.4f} | {mw:12.2f}")

    return table_data

if __name__ == "__main__":
    simulate_paraconsistent_cycle()