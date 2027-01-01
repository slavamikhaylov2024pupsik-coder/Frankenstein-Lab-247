import numpy as np
import pandas as pd

def simulate_entropic_cycle(degradation_rate, regen_efficiency, n_steps=10):
    """
    Симуляция цикла: E_degradation (выделяемая при износе) -> E_regen (энергия восстановления).
    E_out <= E_in (Закон сохранения энергии).
    """
    energy_store = 100.0
    results = []
    
    for i in range(n_steps):
        # Деградация как источник энергии для фазового перехода
        e_degraded = degradation_rate * energy_store
        # Фазовый переход с потерями (Эффективность < 95%)
        e_recovered = e_degraded * regen_efficiency
        
        # Обновление состояния энергии (баланс)
        energy_store = energy_store - e_degraded + e_recovered
        
        results.append({
            "Step": i + 1,
            "Energy_Store": round(energy_store, 4),
            "E_Degraded": round(e_degraded, 4),
            "E_Recovered": round(e_recovered, 4),
            "Stability_Index": round(energy_store / 100.0, 4)
        })
        
    return pd.DataFrame(results)

# Параметры: деградация 5%, КПД регенерации 90% (0.9 < 0.95)
df = simulate_entropic_cycle(0.05, 0.90)

# Вывод таблицы
print(df.to_string(index=False))

# Проверка физической корректности
assert all(df['E_Recovered'] <= df['E_Degraded']), "Violation of energy dissipation constraints"
assert df['E_Recovered'].mean() / df['E_Degraded'].mean() <= 0.95, "Efficiency limit exceeded"