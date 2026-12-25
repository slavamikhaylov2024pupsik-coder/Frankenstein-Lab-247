import numpy as np

def simulate_interface_degradation():
    # Параметры: эффективность передачи сигнала нейроинтерфейса
    # T: время в месяцах
    # D: коэффициент деградации (учитывает рост рубцовой ткани)
    # R: эффект восстановления растительными алкалоидами
    
    months = np.arange(0, 24, 1)
    efficiency = 100.0
    degradation_rate = 0.045
    healing_factor = 0.012
    
    results = []
    current_eff = efficiency
    
    for m in months:
        # Модель: эффективность падает из-за фиброза, но восстанавливается этно-матрицей
        current_eff -= (current_eff * degradation_rate)
        current_eff += (current_eff * healing_factor)
        results.append(max(current_eff, 0))
        
    return results

data = simulate_interface_degradation()
print("Month | Signal Efficiency (%)")
for i, val in enumerate(data):
    print(f"{i:5} | {val:.2f}")

# Расчет долговечности (Half-life of interface integrity)
half_life = np.interp(50.0, data[::-1], np.arange(24)[::-1])
print(f"Calculated half-life: {half_life:.2f} months")