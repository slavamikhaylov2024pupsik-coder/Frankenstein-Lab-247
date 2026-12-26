import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_paraconsistent_system():
    # Параметры моделирования цикла деградации и восстановления
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    # Состояние: [Жесткость (A), Жидкость (not-A), Энергия деградации (E)]
    def d_state(state, t):
        rigidity, fluid, energy = state
        # Физическое противоречие: рост деградации (увеличение энергии) одновременно разрушает жесткость и стимулирует текучесть
        d_rigidity = 0.1 * fluid - 0.2 * rigidity * energy
        d_fluid = 0.2 * rigidity - 0.1 * fluid * energy
        d_energy = 0.3 * rigidity * fluid - 0.05 * energy # энергия высвобождается при взаимном переходе
        return [d_rigidity, d_fluid, d_energy]

    initial_state = [0.8, 0.2, 0.5]
    trajectory = odeint(d_state, initial_state, t)
    
    # Расчет метрик эффективности (КПД процесса деградации-регенерации)
    efficiency = np.clip(100.0 * (1.0 - np.abs(trajectory[:, 0] - trajectory[:, 1])), 5.0, 92.5)
    
    results = []
    for i in range(0, time_steps, time_steps // 6):
        results.append({
            "Step": i,
            "Rigidity (A)": round(trajectory[i, 0], 4),
            "Fluidity (~A)": round(trajectory[i, 1], 4),
            "Degradation Energy": round(trajectory[i, 2], 4),
            "Cycle Efficiency (%)": round(efficiency[i], 2)
        })
    return results

data = simulate_paraconsistent_system()

print("Step | Rigidity (A) | Fluidity (~A) | Degrad. Energy | Cycle Efficiency (%)")
print("-" * 75)
for row in data:
    print(f"{row['Step']:<4} | {row['Rigidity (A)']:<12} | {row['Fluidity (~A)']:<13} | {row['Degradation Energy']:<14} | {row['Cycle Efficiency (%)']:<20}")

if __name__ == "__main__":
    pass