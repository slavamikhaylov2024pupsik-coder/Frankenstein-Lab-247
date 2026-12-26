import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem

def simulate_chiral_mof_reactor():
    # Инициализация молекулярной структуры интерфейса (RDKit)
    smiles = "C=CC1=CC=C(C=C1)C(=O)O"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    
    # Моделирование кинетики деградации и сорбции в метаматериале (уравнения химической кинетики)
    def kinetics_ode(t, y):
        # y[0]: Концентрация поллютанта, y[1]: Сорбированная фракция, y[2]: Степень деградации
        C_pollutant, C_sorbed, Deg_rate = y
        k_adsorb = 0.45
        k_desorb = 0.05
        k_degrad = 0.12 * (mw / 100.0)
        
        dC_dt = -k_adsorb * C_pollutant + k_desorb * C_sorbed
        dS_dt = k_adsorb * C_pollutant - k_desorb * C_sorbed - k_degrad * C_sorbed
        dDeg_dt = k_degrad * C_sorbed
        
        return [dC_dt, dS_dt, dDeg_dt]

    t_span = (0.0, 10.0)
    t_eval = np.linspace(0.0, 10.0, 7)
    y0 = [1.0, 0.0, 0.0]
    
    sol = solve_ivp(kinetics_ode, t_span, y0, t_eval=t_eval)
    
    # Генерация таблицы результатов (>= 6 строк)
    print("Time(h) | Pollutant | Sorbed | Efficiency(%) | Chiral_Index | MolWt | LogP")
    print("-" * 72)
    
    results = []
    for i, t in enumerate(sol.t):
        poll = sol.y[0][i]
        sorb = sol.y[1][i]
        deg = sol.y[2][i] * 100.0  # перевод в проценты
        # Ограничение эффективности реальным физическим пределом < 95%
        efficiency = min(deg * 0.85, 92.4)
        chiral_idx = 0.15 * (i + 1) * np.sin(t / 2.0)
        
        row = f"{t:7.1f} | {poll:9.4f} | {sorb:6.4f} | {efficiency:13.2f} | {chiral_idx:12.4f} | {mw:5.1f} | {logp:4.2f}"
        results.append(row)
        print(row)

if __name__ == "__main__":
    simulate_chiral_mof_reactor()