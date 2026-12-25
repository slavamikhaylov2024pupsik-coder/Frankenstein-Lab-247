import numpy as np

def simulate_regeneration(initial_crack_width, duration_hours):
    # Коэффициент метаболической активности экстремофилов
    metabolic_rate = 0.085 
    # Эффективность осаждения карбоната (физический лимит)
    efficiency = 0.92 
    
    # Моделирование сужения трещины (экспоненциальный распад)
    # L(t) = L0 * exp(-k * t * eff)
    current_width = initial_crack_width * np.exp(-metabolic_rate * duration_hours * efficiency)
    
    # Сохранение энергии: тепловой поток в процессе кристаллизации
    heat_output = (initial_crack_width - current_width) * 150.5 # Joules per unit
    
    return current_width, heat_output

crack_mm = 0.5
time = 72
final_width, energy = simulate_regeneration(crack_mm, time)

print("Simulation Results:")
print(f"Initial crack width: {crack_mm} mm")
print(f"Final crack width: {final_width:.6f} mm")
print(f"Energy released during calcification: {energy:.2f} J")