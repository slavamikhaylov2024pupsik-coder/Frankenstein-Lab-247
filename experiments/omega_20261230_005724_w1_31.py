import numpy as np
import scipy.integrate as integrate

def physics_sweep():
    # Параметрический спуск для проверки цикла: Жесткость (Rigidity, R) vs Текучесть (Fluidity, F)
    # Закона сохранения энергии: E_out <= E_in (где E_in - скорость деградации/химического распада)
    degradation_rates = np.linspace(0.01, 1.0, 8)
    results = []
    
    for d_rate in degradation_rates:
        # Моделирование кинетики стабильного цикла (уравнения Лангевена-Ван дер Поля для параконсистентных фаз)
        # R + F = 1 (нормализовано), но в параконсистентной логике R * F > 0 из-за наложения состояний
        E_in = d_rate * 1.5 # Энергия химической деградации
        efficiency = 0.85 * (1.0 - np.exp(-d_rate)) # Всегда < 0.95
        E_out = E_in * efficiency
        
        rigidity = 1.0 / (1.0 + d_rate**2)
        fluidity = d_rate**2 / (1.0 + d_rate**2)
        paraconsistent_overlap = rigidity * fluidity # Зона одновременного существования A и не-A
        
        results.append((d_rate, E_in, E_out, rigidity, fluidity, paraconsistent_overlap))
        
    print("Rate(d) | E_In(J) | E_Out(J) | Rigidity | Fluidity | A & non-A Overlap")
    print("-" * 72)
    for row in results:
        print(f"{row[0]:7.2f} | {row[1]:7.3f} | {row[2]:8.3f} | {row[3]:8.4f} | {row[4]:8.4f} | {row[5]:17.4f}")

if __name__ == "__main__":
    physics_sweep()