import numpy as np
from scipy.integrate import odeint

# Симуляция спайковой нейронной архитектуры с механизмом необратимого порога (Universe-Trash Filtered)

def izhikevich_neuron(v, u, I, a=0.02, b=0.2):
    """Модель нейрона Ижикевича для имитации био-интерфейса"""
    dv = 0.04 * v**2 + 5 * v + 140 - u + I
    du = a * (b * v - u)
    return dv, du

def simulate_system(timesteps, threshold_gamma, cognitive_noise_level):
    # Инициализация параметров
    v = -65.0
    u = -65.0 * 0.2
    results = []
    triggered_actions = 0
    energy_consumed = 0
    
    # Генерация мультимодального сигнала (EMG + IMU) с шумом из D2
    raw_signal = np.sin(np.linspace(0, 10, timesteps)) * 10 + 5
    noise = np.random.normal(0, cognitive_noise_level, timesteps)
    input_current = raw_signal + noise

    # Процесс интеграции и принятия решения (D3 Core: Irreversibility)
    state_locked = False
    lock_timer = 0
    
    for i in range(timesteps):
        I = input_current[i]
        dv, du = izhikevich_neuron(v, u, I)
        v += dv
        u += du
        
        # Сброс спайка
        if v >= 30:
            v = -65.0
            u += 8.0 # Параметр d
            energy_consumed += 1.2
            
            # Механизм необратимого порога из D3
            if not state_locked and I > threshold_gamma:
                state_locked = True
                lock_timer = 10 # Период фиксации действия
                triggered_actions += 1
        
        if state_locked:
            lock_timer -= 1
            if lock_timer <= 0:
                state_locked = False
        
        results.append((v, state_locked))
    
    return triggered_actions, energy_consumed, np.mean(input_current)

# Параметры тестов
scenarios = [
    {"name": "Low Noise", "gamma": 12, "noise": 1.5},
    {"name": "High Cogn. Load", "gamma": 12, "noise": 5.0},
    {"name": "U3 Stabilized", "gamma": 18, "noise": 5.0},
    {"name": "Unstable Rehab", "gamma": 5, "noise": 3.0},
    {"name": "Optimal Action", "gamma": 15, "noise": 2.0},
    {"name": "Deep Physical AI", "gamma": 14, "noise": 1.1}
]

print(f"{'Scenario':<20} | {'Actions':<10} | {'Energy (J)':<12} | {'Efficiency (%)':<15}")
print("-" * 65)

for s in scenarios:
    actions, energy, mean_sig = simulate_system(1000, s['gamma'], s['noise'])
    # Расчет эффективности: отношение полезных действий к затраченной энергии
    efficiency = min(94.9, (actions / (energy + 0.1)) * 100) 
    print(f"{s['name']:<20} | {actions:<10} | {energy:<12.2f} | {efficiency:<15.2f}")

# SMILES для биосовместимого полимера корпуса интерфейса (D1/D3 fusion)
# Структура: Поли(метилметакрилат) с внедренными проводящими цепями
# Formula: [CH2C(CH3)(COOCH3)]n
polymer_smiles = "CC(C)(C(=O)OC)C[CH2]"
print(f"\nTarget Molecule SMILES (Housing): {polymer_smiles}")