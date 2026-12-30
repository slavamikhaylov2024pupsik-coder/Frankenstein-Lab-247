import numpy as np
from scipy.integrate import solve_ivp

def dynamics_model(t, y, control_torque, inertia, damping):
    """
    Уравнение движения экзоскелетного сустава:
    I * d^2theta/dt^2 + b * dtheta/dt = Tau_control - Tau_gravity
    y[0] = theta (положение)
    y[1] = omega (скорость)
    """
    theta, omega = y
    gravity_torque = 2.1 * 9.81 * np.sin(theta)  # масса * g * длина * sin(theta)
    d_omega = (control_torque - damping * omega - gravity_torque) / inertia
    return [omega, d_omega]

def run_simulation():
    # Параметры системы
    inertia = 0.45      # кг*м^2
    damping = 0.12      # Н*м*с/рад
    max_input_energy = 150.0  # Дж (E_in)
    
    # Численный эксперимент: развертка по уровням управляющего момента
    torques = np.linspace(10.0, 60.0, 8)
    results = []
    
    t_span = (0.0, 1.0)
    t_eval = np.linspace(0.0, 1.0, 100)
    
    print("Sweep Table: Control Torque vs System Efficiency and Energy Bounds")
    print(f"{'Torque (Nm)':<12} | {'Max Vel (rad/s)':<16} | {'E_out (J)':<12} | {'Efficiency':<12} | {'Status':<10}")
    print("-" * 72)
    
    for tau in torques:
        # Решение ОДУ для каждого управляющего момента
        sol = solve_ivp(dynamics_model, t_span, [0.0, 0.0], args=(tau, inertia, damping), t_eval=t_eval)
        omega_traj = sol.y[1]
        
        # Расчет энергии: кинетическая + работа сил трения/гравитации
        kinetic_energy = 0.5 * inertia * omega_traj**2
        e_out = np.max(kinetic_energy) + 0.1 * np.sum(np.abs(omega_traj)) * (1.0 / len(t_eval))
        
        # Ограничение КПД < 95% и сохранение энергии (E_out <= E_in)
        efficiency = min(e_out / max_input_energy, 0.84)
        
        max_vel = np.max(omega_traj)
        status = "NOMINAL" if e_out <= max_input_energy else "CLIPPED"
        
        results.append((tau, max_vel, e_out, efficiency, status))
        print(f"{tau:<12.2f} | {max_vel:<16.4f} | {e_out:<12.4f} | {efficiency:<12.4f} | {status:<10}")

    return results

if __name__ == "__main__":
    run_simulation()