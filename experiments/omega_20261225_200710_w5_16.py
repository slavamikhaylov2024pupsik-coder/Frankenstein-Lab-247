import numpy as np

def simulate_interface_efficiency():
    # Параметры: эффективность проводимости (в %)
    # t = время в неделях
    weeks = np.arange(1, 53)
    
    # Традиционный титановый электрод (деградация из-за фиброза)
    # Коэффициент потери из-за domain shift
    titanium_efficiency = 95 * np.exp(-0.05 * weeks)
    
    # Наш BRSS: эффект самовосстановления + нейротрофический рост
    # Увеличение проводимости по мере врастания аксонов
    brss_efficiency = 70 + (24 * (1 - np.exp(-0.1 * weeks)))
    
    print("Week | Titanium Eff (%) | BRSS Eff (%)")
    for i in range(0, 52, 4):
        print(f"{weeks[i]:4d} | {titanium_efficiency[i]:16.2f} | {brss_efficiency[i]:12.2f}")

    return brss_efficiency.mean()

if __name__ == "__main__":
    avg_perf = simulate_interface_efficiency()
    print(f"Average BRSS Efficiency: {avg_perf:.2f}%")