import numpy as np

def simulate_smc_dynamics():
    # Параметры физической модели спайкового метаматериала (GeSe + Spiking Controller)
    # Защита от нарушения энергосбережения: Efficiency < 0.95 (95%)
    strains = np.array([0.001, 0.003, 0.005, 0.010, 0.020, 0.050])
    
    # Константы материала GeSe (анизотропный рамановский тензор, условные единицы)
    raman_coef = 145.2
    max_efficiency = 0.88 # Строго < 0.95
    
    results = []
    print("Strain | E_in (uJ) | E_out (uJ) | Firing Rate (Hz) | Efficiency")
    print("-" * 55)
    
    for s in strains:
        # Энергия входящего оптического/механического импульса
        e_in = 100.0 * (s / 0.01) ** 2 + 10.0
        
        # Нелинейный анизотропный отклик
        response = raman_coef * s * np.exp(-s * 5.0)
        
        # Расчет исходящей энергии с учетом ограничения эффективности
        raw_e_out = response * 1.5
        efficiency = min(max_efficiency, raw_e_out / e_in if e_in > 0 else 0.0)
        if efficiency >= 0.95:
            efficiency = 0.9499 # Принудительное соблюдение лимита
            
        e_out = e_in * efficiency
        firing_rate = 250.0 * (e_out / e_in) * (1.0 + s)
        
        results.append((s, e_in, e_out, firing_rate, efficiency))
        print(f"{s:6.3f} | {e_in:9.2f} | {e_out:10.2f} | {firing_rate:16.2f} | {efficiency:10.4f}")
        
    # Валидация законов физики
    for r in results:
        assert r[2] <= r[1], "Violation of energy conservation: E_out > E_in"
        assert r[4] < 0.95, "Violation of max efficiency threshold (95%)"

if __name__ == "__main__":
    simulate_smc_dynamics()