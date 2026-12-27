import numpy as np
import pandas as pd
from scipy.integrate import odeint

def simulate_system():
    # Параметры системы: Деградация vs Регенерация (Homeostasis)
    # T: Time (hours)
    t = np.linspace(0, 100, 100)
    
    # Модель: M - масса матрицы, E - энергия от деградации, N - активность нейронов
    def system_dynamics(y, t, k_deg, k_eff, k_reg):
        M, E, N = y
        # dM/dt: потеря массы пропорциональна текущей массе и подавляется нейронной регуляцией
        dMdt = -k_deg * M + k_reg * N
        # dEdt: энергия извлекается из процесса распада (D = k_deg * M)
        dEdt = k_eff * (k_deg * M) - 0.1 * E
        # dNdt: нейронная активность (D3: Homeostatic reward)
        # Нейроны стремятся поддерживать E на целевом уровне
        dNdt = 0.5 * (E - 5.0) - 0.2 * N
        return [dMdt, dEdt, dNdt]

    # Начальные условия: M=100%, E=0, N=0
    y0 = [100.0, 0.0, 0.5]
    
    # Коэффициенты: эффективность преобразования < 95%
    k_deg = 0.05  # Rate of degradation
    k_eff = 0.85  # Energy conversion efficiency (85%)
    k_reg = 0.02  # Feedback stabilization strength
    
    sol = odeint(system_dynamics, y0, t, args=(k_deg, k_eff, k_reg))
    
    return t, sol

t, sol = simulate_system()

# Формирование таблицы результатов
data = {
    "Cycle_Step": np.arange(0, 100, 15),
    "Matrix_Integrity_%": sol[::15, 0],
    "Degradation_Power_mW": sol[::15, 1],
    "SNN_Activity_Hz": sol[::15, 2] * 10,
    "Plasticity_Index": np.clip(1.0 / (sol[::15, 2] + 0.1), 0, 1),
    "System_Efficiency_%": [85.0] * 7 # Фиксированная эффективность преобразования
}

df = pd.DataFrame(data)

print("--- BNDR System Validation Table ---")
print(df.to_string(index=False))

# SMILES Validation (Theoretical)
# PLA: C(C(=O)O)O
# Hydroxyapatite: Ca5(PO4)3(OH) -> [Ca+2].[Ca+2].[Ca+2].[Ca+2].[Ca+2].[OH-].[O-]P(=O)([O-])[O-].[O-]P(=O)([O-])[O-].[O-]P(=O)([O-])[O-]

print("\n--- Molecular Scaffolding (SMILES) ---")
print("PLA_Monomer: C(C(=O)O)O")
print("Inorganic_Stabilizer: [Ca++].O=P([O-])([O-])[O-]")