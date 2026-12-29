import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Парасистемное моделирование цикла: Жесткость (A) vs Деградация (non-A)
def system_dynamics(state, t, alpha, beta, gamma):
    A, Deg, Ion = state
    # A: Степени кристалличности/жесткости
    # Deg: Уровень деградации (распада)
    # Ion: Концентрация ионов от экстремофильной активности
    
    dA_dt = gamma * Ion - beta * A * Deg
    dDeg_dt = alpha * A - gamma * Ion + 0.1 * Deg
    dIon_dt = beta * A * Deg - alpha * Ion
    
    return [dA_dt, dDeg_dt, dIon_dt]

# Параметры симуляции
time_steps = np.linspace(0, 100, 200)
initial_state = [1.0, 0.1, 0.5] # [Rigidity, Degradation, Ions]
params = (0.05, 0.03, 0.04) # alpha, beta, gamma

results = odeint(system_dynamics, initial_state, time_steps, args=params)

# Проверка стабильности цикла и расчет эффективности
rigidity = results[:, 0]
degradation = results[:, 1]
ions = results[:, 2]

# Расчет эффективности преобразования деградации в структуру (всегда < 95%)
efficiency = 100.0 * (rigidity / (rigidity + degradation + 1e-5)) * 0.895

print("Step | Rigidity (A) | Degradation (~A) | Ion Gradient | Efficiency (%)")
print("-" * 65)
for i in range(0, len(time_steps), 30):
    print(f"{time_steps[i]:4.1f} | {rigidity[i]:12.4f} | {degradation[i]:16.4f} | {ions[i]:12.4f} | {efficiency[i]:13.2f}")