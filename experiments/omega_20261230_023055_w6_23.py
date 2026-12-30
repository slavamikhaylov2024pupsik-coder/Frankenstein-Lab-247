import numpy as np
from scipy.integrate import odeint

def model_hydrogel_contraction():
    """
    Симуляция термо-стимулированного сокращения гидрогеля (D1) 
    на основе нейронного входа (D3) и энергетических барьеров (D2).
    """
    # Параметры (Физические константы)
    lcst = 32.0          # Граница фазового перехода (Цельсий)
    mass = 0.05          # Масса сегмента (кг)
    c_p = 4184           # Удельная теплоемкость (Дж/кг*К)
    resistance = 50.0    # Сопротивление проводящего слоя (Ом)
    k_contract = 150.0   # Коэффициент жесткости при сокращении (Н/м)
    ambient_temp = 25.0  # Температура окружающей среды (Цельсий)
    heat_transfer_coeff = 0.5 # Коэффициент теплопотерь

    def system_dynamics(state, t, voltage):
        temp, displacement = state
        
        # Электрический нагрев (P = V^2 / R)
        p_in = (voltage**2) / resistance
        # Теплопотери (Конвекция/Излучение)
        p_out = heat_transfer_coeff * (temp - ambient_temp)
        
        # dTemp/dt
        dTdt = (p_in - p_out) / (mass * c_p)
        
        # dDisplacement/dt (Упрощенная динамика сокращения)
        # Сокращение начинается только выше LCST
        target_displacement = 0.0
        if temp > lcst:
            target_displacement = 0.02 * (temp - lcst) # 2см на градус выше порога
        
        ddisp_dt = 5.0 * (target_displacement - displacement) # Релаксация
        
        return [dTdt, ddisp_dt]

    # Свип по напряжению (имитация нейронного драйва)
    voltages = np.linspace(0, 15, 6)
    time = np.linspace(0, 100, 200)
    
    results = []
    
    for v in voltages:
        initial_state = [ambient_temp, 0.0]
        sol = odeint(system_dynamics, initial_state, time, args=(v,))
        
        final_temp = sol[-1, 0]
        final_disp = sol[-1, 1]
        
        # Энергия и эффективность
        e_in = ((v**2) / resistance) * time[-1]
        e_mech = 0.5 * k_contract * (final_disp**2)
        efficiency = (e_mech / e_in * 100) if e_in > 0 else 0
        
        # Ограничение физики: эффективность < 95%
        if efficiency > 94.9:
            efficiency = 94.9

        results.append([v, final_temp, final_disp * 1000, e_in, e_mech, efficiency])

    # Вывод таблицы
    header = f"{'Voltage(V)':<12} | {'Temp(C)':<10} | {'Disp(mm)':<10} | {'Ein(J)':<10} | {'Emech(J)':<10} | {'Eff(%)':<8}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<10.2f} | {row[4]:<10.4f} | {row[5]:<8.2f}")

if __name__ == "__main__":
    model_hydrogel_contraction()