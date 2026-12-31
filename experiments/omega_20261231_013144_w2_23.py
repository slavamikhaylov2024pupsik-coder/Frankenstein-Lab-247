import numpy as np

def run_neuro_chemical_simulation():
    # Параметры модели ФитцХью-Нагумо и химического реактора
    np.random.seed(42)
    dt = 0.01
    steps = 600
    time = np.linspace(0, steps * dt, 6)
    
    # Инициализация переменных состояния популяции нейронов и реактора
    V = -1.0 * np.ones(10)
    W = 0.0 * np.ones(10)
    a = 0.7
    b = 0.8
    tau = 12.5
    
    # Параметры энергии и эффективности
    E_in_base = 100.0  # Дж/с
    efficiency_limit = 0.92
    
    results = []
    
    # Симуляция во времени с сохранением законов термодинамики
    for step in range(steps):
        noise = np.random.normal(0, 0.5, 10)
        # Уравнения ФитцХью-Нагумо для ансамбля нейронов
        dV = V - (V**3) / 3.0 - W + noise
        dW = (V + a - b * W) / tau
        
        V += dV * dt
        W += dW * dt
        
        if step % 100 == 0:
            # Расчет конверсии и энергии (E_out <= E_in * efficiency)
            mean_activation = np.mean(np.abs(V))
            E_in = E_in_base * (1.0 + 0.1 * np.sin(step * dt))
            E_out = E_in * efficiency_limit * (1.0 / (1.0 + np.exp(-mean_activation)))
            conversion_rate = min(E_out / E_in, efficiency_limit)
            
            results.append({
                "t": step * dt,
                "E_in": round(E_in, 2),
                "E_out": round(E_out, 2),
                "Mean_V": round(float(np.mean(V)), 4),
                "Efficiency": round(conversion_rate, 4)
            })

    # Вывод таблицы параметров (>= 6 строк)
    print(f"{'Time(s)':<10} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Mean_V':<10} | {'Efficiency':<10}")
    print("-" * 60)
    for row in results:
        print(f"{row['t']:<10.2f} | {row['E_in']:<10.2f} | {row['E_out']:<10.2f} | {row['Mean_V']:<10.4f} | {row['Efficiency']:<10.4f}")

if __name__ == "__main__":
    run_neuro_chemical_simulation()