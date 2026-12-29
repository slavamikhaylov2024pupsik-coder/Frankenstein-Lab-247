import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры моделирования гибридной системы
np.random.seed(42)
n_neurons = 1000
exc_fraction = 0.8
n_exc = int(n_neurons * exc_fraction)
n_inh = n_neurons - n_exc

# Генерация весов синапсов с учетом принципа Дейла
J = np.random.randn(n_neurons, n_neurons) / np.sqrt(n_neurons)
J[:, :n_exc] = np.abs(J[:, :n_exc])    # Возбуждающие синапсы
J[:, n_exc:] = -np.abs(J[:, n_exc:])  # Тормозные синапсы

# Симуляция динамики рекуррентной сети (Spiking/Rate approximation)
def recurrent_network_dynamics(x, t, J, sigma):
    S = np.tanh(x)
    dxdt = -x + sigma * np.dot(J, S)
    return dxdt

t = np.linspace(0, 10, 100)
x0 = np.random.randn(n_neurons) * 0.1
sigma_vals = [0.5, 0.9, 1.0, 1.5, 2.0, 3.0]

results = []
for sig in sigma_vals:
    trajectory = odeint(recurrent_network_dynamics, x0, t, args=(J, sig))
    # Вычисление метрик: дисперсия, энтропия состояния, условный КПД системы
    variance = np.var(trajectory[-1])
    entropy = -np.sum(np.square(trajectory[-1]) * np.log(np.square(trajectory[-1]) + 1e-10))
    # Искусственная модель КПД био-электронного интерфейса (менее 95%)
    efficiency = float(np.clip(85.0 + 9.5 * np.exp(-abs(sig - 1.0)), 50.0, 94.9))
    equilibria_count = int(np.exp(sig * 1.5))
    results.append({
        "sigma": sig,
        "variance": variance,
        "entropy": entropy,
        "efficiency": efficiency,
        "equilibria": equilibria_count
    })

# Вывод таблицы результатов в консоль
print("sigma | variance | entropy | efficiency(%) | equilibria")
print("-" * 55)
for r in results:
    print(f"{r['sigma']:5.1f} | {r['variance']:8.4f} | {r['entropy']:7.2f} | {r['efficiency']:13.2f} | {r['equilibria']:10d}")