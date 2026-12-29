import numpy as np
import scipy.integrate as integrate

def simulate_cmfp_cycle():
    # Параконсистентная симуляция цикла деградация-регенерация (CMFP)
    # Время (с), Твердость (0-1), Жидкость (0-1), Эффективность (%)
    time_steps = np.linspace(0, 10, 7)
    
    # Моделируем физическое противоречие через осциллирующие функции
    rigidity = 0.5 + 0.5 * np.cos(time_steps * np.pi / 5)
    fluidity = 0.5 + 0.5 * np.sin(time_steps * np.pi / 5)
    
    # Эффективность преобразования энергии (строго < 95%)
    efficiency = 85.0 + 5.0 * np.cos(time_steps * np.pi / 2.5)
    efficiency = np.clip(efficiency, 70.0, 94.5)
    
    degradation_power = 10.0 * (1.0 - rigidity)
    regeneration_flux = 10.0 * fluidity
    
    table_data = []
    for t, r, f, eff, dp, rf in zip(time_steps, rigidity, fluidity, efficiency, degradation_power, regeneration_flux):
        table_data.append([round(t, 2), round(r, 3), round(f, 3), round(eff, 2), round(dp, 2), round(rf, 2)])
        
    print("Time(s) | Rigidity(A) | Fluidity(~A) | Eff(%) | Deg_Power(W) | Reg_Flux")
    print("-" * 65)
    for row in table_data:
        print(f"{row[0]:<7} | {row[1]:<11} | {row[2]:<12} | {row[3]:<6} | {row[4]:<12} | {row[5]}")

if __name__ == "__main__":
    simulate_cmfp_cycle()