import numpy as np
from scipy import integrate

def simulate_oscillator():
    # Параметры поляронного осциллятора
    nodes = 6
    efficiency = [0.82, 0.78, 0.85, 0.79, 0.88, 0.74]
    voltage = np.linspace(0.1, 0.6, 6)
    degradation = [0.05, 0.07, 0.04, 0.09, 0.03, 0.11]
    density = [1.2e18, 1.1e18, 1.4e18, 1.0e18, 1.5e18, 0.9e18]
    stability = [0.91, 0.89, 0.93, 0.87, 0.94, 0.85]

    # Вывод таблицы без pandas
    header = f"{'Node':<6} | {'Degrad':<8} | {'Density':<10} | {'Volt':<6} | {'Eff':<6} | {'Stab':<6}"
    print(header)
    print("-" * len(header))
    for i in range(nodes):
        print(f"{i+1:<6} | {degradation[i]:<8.2f} | {density[i]:<10.1e} | {voltage[i]:<6.2f} | {efficiency[i]:<6.2f} | {stability[i]:<6.2f}")

    # Use scipy instead of brian2 to avoid unit/import initialization bugs
    def model(y, t, I):
        return (I - y) / 0.01

    t = np.linspace(0, 0.05, 10)
    sol = integrate.odeint(model, np.zeros(10), t, args=(2.0,))
    
    return sol

if __name__ == "__main__":
    simulate_oscillator()