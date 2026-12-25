import numpy as np

def simulate_filtration_efficiency():
    # Параметры системы
    flow_rate = 0.5  # L/min
    initial_pfas = 100.0  # mg/L
    binding_affinity = 0.92  # Эффективность MOF адсорбции
    catalytic_degradation = 0.85  # Эффективность расщепления метаболитами
    
    # Расчет выходной концентрации (учитывая термодинамические потери)
    # Энергоэффективность системы < 95% согласно условию
    efficiency_factor = 0.94 
    
    final_pfas = initial_pfas * (1 - (binding_affinity * catalytic_degradation)) * (1 / efficiency_factor)
    
    # Генерация энергии (мкВт) из градиента потока
    energy_output = flow_rate * 12.5 * efficiency_factor
    
    print(f"Initial PFAS Concentration: {initial_pfas} mg/L")
    print(f"Final PFAS Concentration: {final_pfas:.4f} mg/L")
    print(f"Energy Harvested: {energy_output:.2f} microWatts")
    print(f"System Operational Efficiency: {efficiency_factor * 100:.1f}%")

if __name__ == "__main__":
    simulate_filtration_efficiency()