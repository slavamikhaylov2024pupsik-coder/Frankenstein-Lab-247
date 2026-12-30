import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_degradation_harvesting():
    # Параметры симуляции
    time_steps = 100
    time = np.linspace(0, 10, time_steps)
    
    # Инициализация массивов для таблицы
    degradation_rate = np.linspace(0.01, 0.1, time_steps)
    stored_energy = np.zeros(time_steps)
    harvested_power = np.zeros(time_steps)
    neural_firing_rate = np.zeros(time_steps)
    system_efficiency = np.zeros(time_steps)
    net_entropy = np.zeros(time_steps)
    
    # Начальная масса полимера (условные единицы)
    mass = 100.0
    initial_energy = 500.0
    current_energy = initial_energy
    
    print("Step | Degradation | Mass | Harvested_E | Firing_Rate | Efficiency | Entropy")
    print("-" * 75)
    
    sweep_table = []
    
    for i in range(time_steps):
        # Физика деградации (A и non-A одновременно: распад материи порождает энергию)
        deg = degradation_rate[i]
        delta_mass = mass * deg * 0.1
        mass -= delta_mass
        
        # Энергия от деградации (E_out <= E_in)
        chem_energy_released = delta_mass * 45.2 # кДж/моль эквивалент
        harvested = chem_energy_released * 0.85 # С учетом КПД < 95%
        
        current_energy = min(initial_energy, current_energy - 0.5 + harvested)
        
        # Спайковая активность нейроморфного блока (зависимость от доступной энергии)
        firing = 10.0 * (harvested / 5.0) + np.random.normal(0, 0.5)
        firing = max(0.0, firing)
        
        # КПД системы (строго < 0.95)
        eff = min(0.92, harvested / (chem_energy_released + 1e-5))
        
        # Энтропия деградации
        entropy = (initial_energy - current_energy) / (i + 1)
        
        stored_energy[i] = current_energy
        harvested_power[i] = harvested
        neural_firing_rate[i] = firing
        system_efficiency[i] = eff
        net_entropy[i] = entropy
        
        if i % (time_steps // 10) == 0:
            print(f"{i:4d} | {deg:11.4f} | {mass:4.1f} | {harvested:11.4f} | {firing:11.4f} | {eff:10.4f} | {entropy:7.4f}")
            sweep_table.append((i, deg, mass, harvested, firing, eff, entropy))
            
    return sweep_table

if __name__ == "__main__":
    results = simulate_degradation_harvesting()
    print("-" * 75)
    print("Simulation completed successfully under paraconsistent ontological constraints.")