import numpy as np

def simulate_nare_performance(steps=1000, dt=0.01):
    # Коэффициенты эффективности: 0.92 (менее 95%)
    efficiency = 0.92
    
    # Исходная энергия системы (Joules)
    energy_input = 500.0
    
    # Дрейф нейронного сигнала (D1)
    neural_drift = np.random.normal(0, 0.05, steps)
    
    # Моделирование точности Motion World Model (D3)
    prediction_error = np.zeros(steps)
    current_state = 0.0
    
    for i in range(1, steps):
        # Ошибка предсказания с учетом дрейфа и адаптивной коррекции
        correction_factor = 0.85
        noise = neural_drift[i] * (1 - correction_factor)
        current_state += (0.1 * np.sin(i * 0.1) + noise)
        prediction_error[i] = abs(current_state - np.sin(i * 0.1))
        
    total_work = energy_input * efficiency
    avg_error = np.mean(prediction_error)
    
    print(f"Energy Conserved: {total_work:.2f} J")
    print(f"Average Movement Prediction Error (Degrees): {avg_error * 180 / np.pi:.4f}")
    print(f"System Operational Efficiency: {efficiency * 100:.1f}%")

if __name__ == "__main__":
    simulate_nare_performance()