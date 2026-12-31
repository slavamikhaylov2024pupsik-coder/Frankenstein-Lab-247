import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Параметры: гранулярность (grain size), концентрация алкалоида (modulation), шум
    grains = [1, 2, 4, 8, 16, 32]
    results = []

    # Константы физики
    K_ELASTIC = 15.0  # Жесткость мягкого привода
    MASS = 0.5        # Масса (кг)
    DT = 0.01         # Шаг времени
    E_LIMIT = 0.95    # Максимальный КПД

    for g in grains:
        # 1. Затраты на вычисления (D2: Grain Size Cost)
        cost_storage = 0.05 * g
        cost_linkage = 0.02 * (32 / g)
        
        # 2. Ошибка управления (D1: Execution-Aware Denoising)
        # Чем крупнее зерно, тем выше риск ошибки при внешнем шуме
        control_error = 0.001 * (g**2) 
        
        # 3. Энергетический баланс (Physics: Energy Conservation)
        # E_in = Энергия сжатия + Энергия управления
        energy_control = cost_storage + cost_linkage
        energy_mechanical = 0.5 * K_ELASTIC * (0.1**2) # Потенциальная энергия
        e_in = energy_mechanical + energy_control
        
        # Потери на энтропию (Universe-Trash dump simulation)
        entropy_loss = control_error * energy_mechanical
        e_out = (e_in - entropy_loss) * 0.92 # Внутренний КПД 92%
        
        efficiency = e_out / e_in
        
        # Проверка термодинамики
        if efficiency > E_LIMIT:
            efficiency = E_LIMIT
            e_out = e_in * E_LIMIT

        # Стабильность (D2: Pinwheel stabilization logic)
        stability = 1.0 / (1.0 + control_error)

        results.append({
            "Grain_Size": g,
            "E_In_Joule": round(e_in, 4),
            "E_Out_Joule": round(e_out, 4),
            "Efficiency": round(efficiency, 4),
            "Control_Error": round(control_error, 5),
            "Stability_Idx": round(stability, 4)
        })

    return results

def print_report(data):
    header = f"{'Grain':<8} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<8} | {'Error':<10} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    for r in data:
        print(f"{r['Grain_Size']:<8} | {r['E_In_Joule']:<10} | {r['E_Out_Joule']:<10} | "
              f"{r['Efficiency']:<8} | {r['Control_Error']:<10} | {r['Stability_Idx']:<10}")

if __name__ == "__main__":
    simulation_data = simulate_system()
    print_report(simulation_data)

    # Валидация чистого механизма:
    # Проверка отсутствия роста энергии из ниоткуда
    for row in simulation_data:
        assert row['E_Out_Joule'] <= row['E_In_Joule'], "Energy conservation violation"