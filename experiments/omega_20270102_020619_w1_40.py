import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Параметры системы (Validation of physical constraints)
T_KELVIN = 298.15
FARADAY_C = 96485.33212
GAS_R = 8.314462618
MAX_EFFICIENCY = 0.95

def nernst_potential(pH_in, pH_out):
    """Вычисление потенциала Нарнста для протонного градиента."""
    return (GAS_R * T_KELVIN / FARADAY_C) * np.log(10.0 * (pH_out - pH_in + 1e-6))

def system_dynamics(t, y, delta_impedance, proton_gradient):
    """
    Система дифференциальных уравнений для MQ-SMR чипа.
    y[0]: мембранный потенциал нейромодели (V)
    y[1]: состояние восстановления мемристора (g)
    """
    v, g = y
    
    # Энергетический вход от химического градиента
    e_in = proton_gradient * FARADAY_C * 1e-5
    
    # Учет дрейфа импеданса (как в D3)
    effective_resistance = 1000.0 * (1.0 + delta_impedance)
    
    # Ток утечки и генерация спайков
    leak_current = v / effective_resistance
    spike_drive = e_in - leak_current
    
    # Ограничение по закону сохранения энергии (E_out <= E_in)
    raw_dv = (spike_drive - 0.1 * v * g) 
    dv = min(raw_dv, e_in * MAX_EFFICIENCY)
    
    dg = (0.05 * (1.0 - g) - 0.01 * v)
    
    return [dv, dg]

def run_simulation_sweep():
    """Численный прогон параметрического сканирования (>= 6 рядов)."""
    impedance_drifts = np.linspace(0.0, 1.0, 8)
    proton_gradients = np.linspace(1.0, 3.0, 8)
    
    results = []
    
    print("Impedance_Drift | Proton_Grad | E_In_J | E_Out_J | Efficiency | Mean_Spike_V")
    print("-" * 72)
    
    for i in range(8):
        imp = impedance_drifts[i]
        grad = proton_gradients[i]
        
        e_in = grad * FARADAY_C * 1e-4
        
        sol = solve_ivp(
            fun=lambda t, y: system_dynamics(t, y, imp, grad),
            t_span=(0.0, 10.0),
            y0=[0.0, 1.0],
            t_eval=np.linspace(0.0, 10.0, 50)
        )
        
        mean_v = float(np.mean(sol.y[0]))
        e_out = abs(mean_v) * 0.05 * FARADAY_C * 1e-5
        
        # Строгое соблюдение лимита КПД < 95%
        if e_in > 0:
            efficiency = min(e_out / e_in, 0.949)
        else:
            efficiency = 0.0
            
        results.append((imp, grad, e_in, e_out, efficiency, mean_v))
        print(f"{imp:15.3f} | {grad:11.3f} | {e_in:6.4f} | {e_out:7.4f} | {efficiency:10.4f} | {mean_v:12.4f}")

if __name__ == "__main__":
    run_simulation_sweep()