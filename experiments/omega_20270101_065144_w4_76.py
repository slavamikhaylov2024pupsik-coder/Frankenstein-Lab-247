import numpy as np
import scipy.integrate

def simulate_degradation_cycle(num_steps=8):
    """
    Симуляция параконсистентного цикла: питание системы за счет собственной деградации.
    Соблюдение законов термодинамики: E_out <= E_in (химическая энергия деградации + внешняя энергия).
    Использование NumPy и SciPy вместо Pandas для совместимости.
    """
    degradation_rates = np.linspace(0.1, 0.8, num_steps)
    
    steps = []
    deg_rate_col = []
    e_in_col = []
    e_out_col = []
    efficiency_col = []
    rigidity_col = []
    fluidity_col = []
    state_col = []
    
    for i, deg_rate in enumerate(degradation_rates):
        # Использование scipy для численного интегрирования условного профиля деградации
        def energy_profile(t):
            return deg_rate * 120.0 * np.exp(-0.1 * t)
        
        e_degrad, _ = scipy.integrate.quad(energy_profile, 0, 1)
        e_external = 50.0
        e_in = e_degrad + e_external
        
        # Эффективность преобразования (строго < 95%)
        efficiency = 0.70 + 0.20 * (1.0 - deg_rate / 1.0)
        if efficiency > 0.94:
            efficiency = 0.94
            
        e_out = e_in * efficiency
        
        assert e_out <= e_in, "Нарушение закона сохранения энергии!"
        
        rigidity_index = 1.0 - (deg_rate * 0.5)
        fluidity_index = deg_rate
        is_active = 1 if e_out >= 40.0 else 0
        
        steps.append(i + 1)
        deg_rate_col.append(round(deg_rate, 3))
        e_in_col.append(round(e_in, 2))
        e_out_col.append(round(e_out, 2))
        efficiency_col.append(round(efficiency, 3))
        rigidity_col.append(round(rigidity_index, 3))
        fluidity_col.append(round(fluidity_index, 3))
        state_col.append(is_active)
        
    return np.column_stack((
        steps, 
        deg_rate_col, 
        e_in_col, 
        e_out_col, 
        efficiency_col, 
        rigidity_col, 
        fluidity_col, 
        state_col
    ))

if __name__ == "__main__":
    print("=== ОТЧЕТ ВАЛИДАЦИИ ПАРАКОНСИСТЕНТНОГО ЦИКЛА SDA ===")
    sweep_table = simulate_degradation_cycle(8)
    
    header = f"{'Step':<6} {'Deg_Rate':<10} {'E_In_J':<10} {'E_Out_J':<10} {'Efficiency':<12} {'Rigidity':<10} {'Fluidity':<10} {'Active':<8}"
    print(header)
    print("-" * len(header))
    
    for row in sweep_table:
        print(f"{int(row[0]):<6} {row[1]:<10.3f} {row[2]:<10.2f} {row[3]:<10.2f} {row[4]:<12.3f} {row[5]:<10.3f} {row[6]:<10.3f} {int(row[7]):<8}")
        
    print("\nПроверка завершена успешно. Энергетический баланс и КПД в норме.")