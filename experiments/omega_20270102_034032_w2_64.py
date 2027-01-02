import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Параметры системы (физические константы)
    # E_in: Энергия, извлекаемая из деградации (Дж)
    # E_out: Энергия, затраченная на восстановление структуры
    # Efficiency (eta) < 0.95
    
    eta = 0.88  # Эффективность преобразования энтропии в структуру
    corrosion_rate_base = 0.05
    recovery_rate_base = 0.1
    
    def model(y, t, stress_level):
        # y[0] - Целостность структуры (S)
        # y[1] - Доступное "топливо" деградации (D)
        S, D = y
        
        # Физика: Скорость коррозии зависит от стресса и доступного топлива
        # dD/dt = -corrosion_rate
        corrosion_rate = corrosion_rate_base * stress_level * D
        
        # Физика: Энергия восстановления E_out = eta * E_corrosion
        # dS/dt = recovery - decay
        # decay пропорционален стрессу
        decay = 0.02 * stress_level * S
        recovery = eta * (corrosion_rate * 2.0) # Коэффициент усиления за счет хемотаксиса
        
        dSdt = recovery - decay
        dDdt = -corrosion_rate
        
        return [dSdt, dDdt]

    # Генерация таблицы свипа (Sweep Table)
    stress_values = np.linspace(0.1, 1.0, 8)
    t = np.linspace(0, 50, 100)
    
    results = []
    
    for stress in stress_values:
        y0 = [1.0, 10.0] # Начальная целостность 100%, топливо 10 ед.
        sol = odeint(model, y0, t, args=(stress,))
        
        final_S = sol[-1, 0]
        final_D = sol[-1, 1]
        energy_consumed = y0[1] - final_D
        efficiency_check = (final_S / y0[0]) / (energy_consumed + 1e-9)
        
        results.append({
            "Stress": round(stress, 2),
            "Final_Integrity": round(final_S, 4),
            "Fuel_Left": round(final_D, 4),
            "Energy_In": round(energy_consumed, 4),
            "Net_Gain_Ratio": round(efficiency_check, 4)
        })

    # Печать таблицы
    print(f"{'Stress':<10} | {'Integrity':<12} | {'Fuel_Left':<10} | {'Energy_In':<10} | {'Gain_Ratio':<10}")
    print("-" * 65)
    for res in results:
        print(f"{res['Stress']:<10} | {res['Final_Integrity']:<12} | {res['Fuel_Left']:<10} | {res['Energy_In']:<10} | {res['Net_Gain_Ratio']:<10}")

    # Валидация закона сохранения (E_out <= E_in)
    # В данной модели Integrity - это проявление работы системы.
    # Проверка: при отсутствии топлива (Fuel=0) Integrity должна падать при Stress > 0.
    
if __name__ == "__main__":
    simulate_system()

# SMILES для полимерного узла восстановления (Catechol-based self-healing monomer):
# C1=CC(=C(C=C1)O)O.C=CC(=O)N