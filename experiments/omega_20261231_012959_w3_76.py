import numpy as np
import scipy.integrate as integrate

def thermodynamic_cycle_simulation():
    # Параметры моделирования цикла деградации-регенерации (A & non-A)
    # Время симуляции: 100 шагов
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    # Входная энергия деградации поллютантов (E_in)
    e_in = 100.0 * np.ones_like(t)
    
    # Эффективность преобразования энергии (строго < 0.95 согласно требованиям)
    efficiency = 0.85
    
    # Состояние ригидности (A) и текучести (non-A) как паранепротиворечивые фазы
    # Фаза A (Твердость кристалла)
    phase_rigid = np.cos(t)**2 
    # Фаза non-A (Текучесть/деградация полимера)
    phase_fluid = np.sin(t)**2 
    
    # Выходная полезная энергия (E_out = E_in * efficiency * баланс фаз)
    e_out = e_in * efficiency * (0.5 + 0.5 * np.abs(phase_rigid - phase_fluid))
    
    # Проверка сохранения энергии (E_out <= E_in всегда)
    assert np.all(e_out <= e_in), "Нарушение закона сохранения энергии!"
    
    # Формирование таблицы результатов (>= 6 строк)
    print("Row | Time (s) | E_in (J) | E_out (J) | Rigid (A) | Fluid (non-A) | Efficiency")
    print("-" * 75)
    
    results = []
    indices = np.linspace(0, time_steps - 1, 6, dtype=int)
    for idx in indices:
        row_str = f"{idx:3d} | {t[idx]:8.2f} | {e_in[idx]:8.2f} | {e_out[idx]:9.2f} | {phase_rigid[idx]:9.4f} | {phase_fluid[idx]:11.4f} | {e_out[idx]/e_in[idx]:10.2f}"
        print(row_str)
        results.append((t[idx], e_in[idx], e_out[idx], phase_rigid[idx], phase_fluid[idx]))
        
    return results

if __name__ == "__main__":
    thermodynamic_cycle_simulation()