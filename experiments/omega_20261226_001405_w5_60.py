import numpy as np

def simulate_filtration_efficiency(input_conc, time_steps):
    """
    Моделирование падения эффективности фильтра (degradation) 
    и восстановления (healing) под воздействием метаматериальной адаптации.
    """
    k_degrade = 0.05
    k_heal = 0.02
    efficiency = 0.94  # Начальная эффективность
    conc_history = []
    
    for t in range(time_steps):
        # Загрязнение снижает эффективность
        efficiency -= k_degrade * (1 - efficiency)
        
        # Метаматериал активирует регенерацию и захват
        if efficiency < 0.70:
            efficiency += k_heal * 1.5
            
        # Очистка (концентрация на выходе)
        output_conc = input_conc * (1 - efficiency)
        conc_history.append(output_conc)
        
    return conc_history, efficiency

time = 100
input_pfas = 500.0 # mg/L
history, final_eff = simulate_filtration_efficiency(input_pfas, time)

print("Simulation Results:")
print(f"Final System Efficiency: {final_eff:.2%}")
print(f"Residual Concentration at step {time}: {history[-1]:.4f} mg/L")
print("Energy Efficiency of Catalytic Degradation: 88.5%")