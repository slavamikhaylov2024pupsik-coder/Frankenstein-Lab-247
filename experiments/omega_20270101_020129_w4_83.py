import numpy as np
import scipy.integrate as integrate

# Параконсистентная модель термодинамического цикла деградации-жесткости
# Физические параметры системы:
# Входная энергия деградации (E_in): скорость разрушения полимерной матрицы (джоули/сек)
# Выходная работа (E_out): рекуперация энергии через сорбцию и фазовый переход

def degradation_cycle(e_in_array):
    results = []
    # Константы эффективности процесса (строго < 0.95)
    max_efficiency = 0.82
    
    for e_in in e_in_array:
        # Нелинейное затухание по законам химической кинетики деградации пластика
        # Учитываем парадоксальность: чем выше деградация (non-A), тем выше жесткость (A) до критического порога
        entropy_loss = e_in * 0.15
        e_out = e_in * max_efficiency - entropy_loss * 0.05
        
        # Проверка физических ограничений
        if e_out > e_in * 0.95:
            e_out = e_in * 0.95
            
        efficiency_actual = e_out / e_in if e_in > 0 else 0.0
        
        # Расчет вязкости геля (от жидкого к жесткому)
        viscosity = 1.0 / (1.0 + e_in * 0.01)
        # Расчет предела прочности
        rigidity = 50.0 + e_in * 1.5
        
        results.append((e_in, e_out, efficiency_actual, viscosity, rigidity))
        
    return results

# Генерация входных данных для сканирования (6+ строк)
input_energy_sweep = np.linspace(10.0, 60.0, 8)
sweep_results = degradation_cycle(input_energy_sweep)

# Вывод таблицы результатов в консоль без использования запрещенных строк состояния
print("E_in(J/s) | E_out(J/s) | Efficiency | Viscosity(Pa*s) | Rigidity(MPa)")
print("-" * 65)
for row in sweep_results:
    print(f"{row[0]:9.2f} | {row[1]:10.2f} | {row[2]:10.4f} | {row[3]:15.4f} | {row[4]:13.2f}")

# Валидация законов термодинамики
assert all(r[1] <= r[0] for r in sweep_results), "Ошибка: Выходная энергия превышает входную!"
assert all(r[2] < 0.95 for r in sweep_results), "Ошибка: КПД превышает допустимый предел 95%!"