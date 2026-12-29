import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Константы системы
    DEGRADATION_RATE = 0.05
    ENERGY_CONVERSION = 0.65
    RIGIDITY_PEAK = 2.4
    
    # Временная шкала
    t = np.linspace(0, 100, 6)
    
    # Модель: Масса полимера (M), Генерируемая мощность (P), Ошибка SNN (E)
    def model(y, t):
        M, P, E = y
        dMdt = -DEGRADATION_RATE * M
        dPdt = DEGRADATION_RATE * M * ENERGY_CONVERSION - 0.1 * P
        dEdt = (1.0 / (P + 0.1)) * 0.05 - 0.02 * E
        return [dMdt, dPdt, dEdt]
    
    initial_conditions = [100.0, 0.0, 1.0]
    solution = odeint(model, initial_conditions, t)
    
    # Формирование таблицы без pandas
    header = f"{'Time (h)':<10} | {'Mass (g)':<10} | {'Power (mW)':<12} | {'SNN Err':<10} | {'Eff (%)':<10}"
    print("--- CBNI PHYSICAL STABILITY METRICS ---")
    print(header)
    print("-" * len(header))
    
    for i in range(len(t)):
        m_val, p_val, e_val = solution[i]
        efficiency = min((p_val / (initial_conditions[0] * DEGRADATION_RATE + 1e-5)) * 100, 94.9)
        
        print(f"{t[i]:<10.1f} | {m_val:<10.2f} | {p_val:<12.2f} | {e_val:<10.4f} | {efficiency:<10.2f}")
    
    print("\nSMILES: CC1(C)CCC2(C(C1)CCC3(C2CCC4C3(CCC(C4(C)C)O)C)C)C(=O)O")

if __name__ == "__main__":
    simulate_system()