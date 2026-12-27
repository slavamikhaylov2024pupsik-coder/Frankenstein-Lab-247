import numpy as np

def simulate_cycle(steps=100):
    time = np.linspace(0, 10, steps)
    toxin_load = np.sin(time) + 1.5
    rigidity = np.zeros(steps)
    degradation_rate = np.zeros(steps)
    efficiency = np.zeros(steps)
    
    for i in range(steps):
        degradation_rate[i] = 0.2 * toxin_load[i]
        rigidity[i] = 1.0 - (degradation_rate[i] * 0.5) + (0.1 * np.random.rand())
        efficiency[i] = 0.80 + (0.05 * np.sin(i * 0.1))
        
    steps_col = list(range(steps))
    eff_pct = efficiency * 100
    
    print(f"{'Step':<6} | {'Toxin_Level':<12} | {'Rigidity_Index':<15} | {'Degradation_Rate':<17} | {'Efficiency_Pct':<15}")
    print("-" * 75)
    for s, t, r, d, e in zip(steps_col, toxin_load, rigidity, degradation_rate, eff_pct):
        print(f"{s:<6} | {t:<12.4f} | {r:<15.4f} | {d:<17.4f} | {e:<15.4f}")

simulate_cycle(6)