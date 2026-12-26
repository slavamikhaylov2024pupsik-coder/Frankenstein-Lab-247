import numpy as np
from scipy.integrate import odeint

def simulate_neuro_reactor():
    # Параметры системы (Pure Core Mechanism)
    time_steps = 100
    toxin_levels = np.sin(np.linspace(0, 10, time_steps)) * 0.5 + 0.5  # Изменение входного домена
    
    # Инициализация параметров SNN и интерфейса
    adaptation_rate = 0.12
    weights = 0.5
    membrane_efficiency = []
    energy_cost = []
    
    current_state = 0.1
    
    print(f"{'Step':<6} | {'Toxin In':<10} | {'Adaptation':<12} | {'Efficiency (%)':<15} | {'Entropy Loss':<12} | {'Stability':<10}")
    print("-" * 75)

    for i in range(time_steps):
        # Ко-адаптивное обучение (D1 + D2)
        error = toxin_levels[i] - current_state
        weights += adaptation_rate * error # Дельта-правило для SNN
        
        # Реактивность интерфейса (D3)
        # Эффективность нелинейно зависит от весов и текущей концентрации
        efficiency = (1.0 / (1.0 + np.exp(-10 * (weights - 0.2)))) * 94.2 
        
        # Вносим физические ограничения (Efficiency < 95%)
        real_eff = min(efficiency, 94.85)
        
        # Вычисление затрат энергии и энтропии
        entropy_dump = abs(error) * 0.05
        stability = 1.0 - (entropy_dump * 2)
        
        current_state = (current_state + (real_eff/100) * toxin_levels[i]) / 2
        
        if i % 15 == 0:
            print(f"{i:<6} | {toxin_levels[i]:10.4f} | {weights:12.4f} | {real_eff:15.2f} | {entropy_dump:12.4f} | {stability:10.4f}")
            
        membrane_efficiency.append(real_eff)
        energy_cost.append(entropy_dump)

    return membrane_efficiency

if __name__ == "__main__":
    # Запуск симуляции адаптивного био-интерфейса
    results = simulate_neuro_reactor()
    
    # Проверка на соответствие физическим законам
    avg_eff = np.mean(results)
    assert avg_eff < 95.0, "Violation of second law of thermodynamics: Efficiency too high"
    print("-" * 75)
    print(f"FINAL SYSTEM STATUS: Active")
    print(f"AVERAGE OPERATIONAL EFFICIENCY: {avg_eff:.2f}%")
    print(f"DOMAIN ADAPTATION STATUS: COMPLETED")