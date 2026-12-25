import numpy as np

def simulate_neuro_stability():
    # Параметры: дрейф сигнала без адаптации и с био-адаптивной коррекцией
    time_steps = 100
    noise = np.random.normal(0, 0.05, time_steps)
    
    # Исходная точность распознавания
    raw_accuracy = 0.85 - (np.linspace(0, 0.4, time_steps) + noise)
    
    # Адаптивная коррекция с использованием био-сенсора (эффективность 92%)
    adaptation_factor = 0.92
    stable_accuracy = 0.85 - (np.linspace(0, 0.4, time_steps) + noise) * (1 - adaptation_factor)
    
    avg_raw = np.mean(raw_accuracy)
    avg_stable = np.mean(stable_accuracy)
    
    print(f"Raw prosthetic stability: {avg_raw:.4f}")
    print(f"Bio-adaptive stability: {avg_stable:.4f}")
    print(f"Improvement factor: {avg_stable/avg_raw:.2f}x")

if __name__ == "__main__":
    simulate_neuro_stability()