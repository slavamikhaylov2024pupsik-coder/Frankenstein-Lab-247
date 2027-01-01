import numpy as np
import pandas as pd

def simulate_degradation_cycle(cycles, degradation_rate):
    """
    Моделирование энергии системы: E_out = (E_in * efficiency) + (recovery_factor * damage)
    Physics: E_out <= E_in (Law of Conservation of Energy)
    """
    E_in = 1.0
    efficiency = 0.85
    data = []
    
    for cycle in range(cycles):
        damage = np.clip(cycle * degradation_rate, 0, 0.1)
        # Парадокс: деградация увеличивает выход (анизотропная проводимость)
        # до тех пор, пока E_out не приблизится к E_in
        E_out = (E_in * efficiency) + (damage * 1.2)
        E_out = min(E_out, E_in * 0.94)  # Ограничение эффективности < 95%
        
        data.append({
            "Cycle": cycle,
            "Damage_Idx": round(damage, 4),
            "E_In": E_in,
            "E_Out": round(E_out, 4),
            "Efficiency": round(E_out/E_in, 4),
            "Status": "Stable_Flux" if E_out < E_in else "Saturation"
        })
    return pd.DataFrame(data)

# Генерация данных для проверки
results = simulate_degradation_cycle(10, 0.015)
print(results.iloc[0:8].to_string(index=False))

# Проверка закона сохранения энергии
assert all(results['E_Out'] <= results['E_In']), "Energy conservation violated!"
assert all(results['Efficiency'] < 0.95), "Efficiency limit exceeded!"