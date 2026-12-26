import numpy as np

def simulate_self_healing_efficiency(cycles, initial_conductance):
    # Моделирование деградации и восстановления мемристорной матрицы
    # Эффективность < 95% за счет энтропийных потерь при фазовом переходе
    conductance = initial_conductance
    decay_rate = 0.12
    healing_efficiency = 0.92
    
    results = []
    for i in range(cycles):
        # Деградация проводимости из-за микротрещин
        damage = np.random.uniform(0.05, 0.15)
        conductance *= (1 - damage)
        
        # Реакция самовосстановления (римский бетон + мемристорный отклик)
        # Восстановление пропорционально остаточной энергии
        restored = conductance * healing_efficiency * (1 - decay_rate)
        conductance = restored
        
        results.append(conductance)
        
    return np.array(results)

cycles = 10
initial_g = 1.0
data = simulate_self_healing_efficiency(cycles, initial_g)

print("Цикл | Состояние проводимости (норм.)")
for i, g in enumerate(data):
    print(f"{i+1:4d} | {g:.4f}")

efficiency_loss = (1 - data[-1]/initial_g) * 100
print(f"Итоговая потеря эффективности после {cycles} циклов: {efficiency_loss:.2f}%")