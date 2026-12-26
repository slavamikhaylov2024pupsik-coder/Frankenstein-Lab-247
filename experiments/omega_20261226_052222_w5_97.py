import numpy as np

def simulate_entropy_oscillator(steps=10):
    """
    Моделирование цикла деградации и топологического переключения.
    Использование стандартных библиотек (numpy) вместо pandas.
    """
    header = f"{'Step':<6} | {'Eta':<8} | {'G-Factor':<10} | {'Cond(uS)':<10} | {'Eff(%)':<8} | {'State'}"
    print(header)
    print("-" * len(header))
    
    eta = 0.5
    for i in range(steps):
        g_eta = (2 * eta + 1) * np.sqrt(4 * eta**2 - 1) / (3 * np.sqrt(3) * eta**2) if eta > 0.5 else 0.0
        conductivity = 100 * (1 - 0.05 * i) * (0.8 + 0.2 * np.sin(i))
        efficiency = 94.5 - (0.5 * i)
        state = "Topological" if g_eta > 0 else "Normal"
        
        print(f"{i:<6} | {eta:<8.4f} | {g_eta:<10.4f} | {conductivity:<10.2f} | {efficiency:<8.2f} | {state}")
        
        eta += 0.02

simulate_entropy_oscillator(8)