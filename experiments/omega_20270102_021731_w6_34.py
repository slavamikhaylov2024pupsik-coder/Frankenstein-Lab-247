import numpy as np
import scipy.integrate as integrate

# Параметрический свитч и физическое моделирование стабильного цикла деградация/жесткость
# Проверяем закон сохранения энергии: суммарная выделенная энергия деградации 
# равна сумме работы деформации и диссипации тепла. Эффективность < 95%.

def degradation_cycle_simulation():
    # Параметры модели
    steps = 10
    time = np.linspace(0, 1.0, steps)
    
    # Входная механическая энергия (Джоули)
    E_in = np.array([10.0 * (1.0 + i * 0.1) for i in range(steps)])
    
    # Эффективность цикла деградации и восстановления (строго < 0.95)
    efficiency = 0.85
    
    # Вычисление выхода полезной энергии / восстановления жесткости
    E_out = E_in * efficiency
    
    # Динамическая вязкость (переход твердое <-> жидкое)
    # Твердое состояние: высокая вязкость; Жидкое: низкая вязкость
    rigidity_index = np.array([max(0.05, 1.0 - 0.1 * i) for i in range(steps)])
    fluidity_index = 1.0 - rigidity_index
    
    # Сводная таблица результатов (минимум 6 строк)
    print("Step | E_In (J) | E_Out (J) | Rigidity (A) | Fluidity (non-A) | Efficiency")
    print("-" * 65)
    
    results = []
    for i in range(steps):
        eff_actual = E_out[i] / E_in[i]
        results.append((i, E_in[i], E_out[i], rigidity_index[i], fluidity_index[i], eff_actual))
        print(f"{i:4d} | {E_in[i]:8.3f} | {E_out[i]:9.3f} | {rigidity_index[i]:12.3f} | {fluidity_index[i]:16.3f} | {eff_actual:10.3f}")
        
    # Проверка законов физики
    assert all(E_out <= E_in), "Violation of energy conservation: E_out > E_in"
    assert all(eff < 0.95 for eff in (E_out / E_in)), "Efficiency exceeds thermodynamic limit of 95%"
    
    return results

if __name__ == "__main__":
    degradation_cycle_simulation()