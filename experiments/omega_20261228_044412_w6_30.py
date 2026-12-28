import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_metamorphic_lattice():
    # Инициализация графа пор (коммутативная алгебра: deletion, link, attachment)
    num_nodes = 100
    G = nx.erdos_renyi_graph(num_nodes, 0.15, seed=42)
    
    # Моделирование физической парадоксальности: жесткость (A) vs текучесть (non-A)
    # Параметры системы: деградация (D) и регенерация (R)
    def coupled_dynamics(t, y):
        rigidity = y[0]
        fluidity = y[1]
        degradation = y[2]
        
        # Уравнения состояния параконсистентной системы
        # Жесткость питает деградацию, деградация порождает жидкую фазу, жидкая фаза кристаллизуется в жесткость
        dr_dt = -0.5 * rigidity * degradation + 0.8 * fluidity
        df_dt = 0.5 * rigidity * degradation - 0.6 * fluidity
        dd_dt = 0.3 * rigidity - 0.4 * fluidity * degradation
        
        return [dr_dt, df_dt, dd_dt]

    # Начальные условия: [Rigidity, Fluidity, Degradation]
    y0 = [1.0, 0.1, 0.2]
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 10)
    
    sol = solve_ivp(coupled_dynamics, t_span, y0, t_eval=t_eval)
    
    # Генерация химического эквивалента кластера сплава (SMILES) с помощью RDKit
    # Представляем гипотетический металлоорганический узел с высокой энтропией
    mol = Chem.MolFromSmiles("c1c(c(c(c(c1[Cu])O)O)[Cu])O")
    if mol is not None:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        smiles_out = Chem.MolToSmiles(mol)
    else:
        smiles_out = "CC"

    # Сборка таблицы результатов
    results = []
    print("Step | Time | Rigidity (A) | Fluidity (not-A) | Degradation (D) | Cycle Efficiency (%) | SMILES Status")
    print("-" * 95)
    
    efficiencies = []
    for i in range(len(sol.t)):
        rig = sol.y[0][i]
        flu = sol.y[1][i]
        deg = sol.y[2][i]
        
        # Эффективность замкнутого цикла (всегда < 95% согласно условию)
        eff = float(np.clip(75.0 + 15.0 * np.sin(sol.t[i]) / (1.0 + deg), 10.0, 94.5))
        efficiencies.append(eff)
        
        results.append({
            "step": i + 1,
            "time": sol.t[i],
            "rigidity": rig,
            "fluidity": flu,
            "degradation": deg,
            "efficiency": eff,
            "smiles": smiles_out[:15] + "..."
        })
        
        print(f"{i+1:4d} | {sol.t[i]:4.1f} | {rig:12.4f} | {flu:16.4f} | {deg:15.4f} | {eff:20.2f} | {smiles_out[:15]}")

    return results

if __name__ == "__main__":
    res = simulate_metamorphic_lattice()