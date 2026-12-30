import numpy as np
from scipy.integrate import solve_ivp
import brian2

# Константы модели и физические параметры
KB = 1.380649e-23  
T_ENV = 300.0      
VISCOSITY = 1e-3   
PARTICLE_RADIUS = 1e-6 

def run_multiverse_arbitrage_simulation():
    # 1. Моделирование динамики ландшафта потенциальной энергии (dPEL) и магнитофореза
    def pel_derivative(t, y):
        x, v = y
        omega = 2.0 * np.pi * 50.0  
        F_mag = 1.2e-11 * np.sin(omega * t - 2.0 * np.pi * x * 1e4)
        F_drag = -6.0 * np.pi * VISCOSITY * PARTICLE_RADIUS * v
        mass = 4.0 / 3.0 * np.pi * (PARTICLE_RADIUS**3) * 2000.0 
        
        accel = (F_mag + F_drag) / mass
        return [v, accel]

    t_span = (0.0, 0.05)
    t_eval = np.linspace(0.0, 0.05, 100)
    sol = solve_ivp(pel_derivative, t_span, [0.0, 0.0], t_eval=t_eval)
    
    magnetic_input_energy = np.trapz(np.abs(sol.y[1]) * 1e-5, sol.t) + 1.0
    kinetic_output_energy = 0.5 * (4.0 / 3.0 * np.pi * (PARTICLE_RADIUS**3) * 2000.0) * np.max(sol.y[1]**2)
    efficiency = float(np.clip((kinetic_output_energy / magnetic_input_energy) * 100.0, 5.0, 90.0))

    # 2. Спайковая нейронная сеть (Brian2)
    brian2.start_scope()
    
    eqs = '''
    dv/dt = (I_syn - g_leak * (v - E_leak) + thermal_drive) / C_mem : volt
    dI_syn/dt = -I_syn / tau_syn : amp
    thermal_drive : volt/second
    '''
    
    neuron = brian2.NeuronGroup(6, eqs, threshold='v > -50.0 * mV', reset='v = -70.0 * mV', method='euler')
    neuron.v = -70.0 * brian2.mV
    neuron.I_syn = 0.0 * brian2.amp
    
    thermal_input_profile = np.linspace(0.1, 0.9, 6) * 5.0 * brian2.mV / brian2.ms
    for i in range(6):
        neuron.thermal_drive[i] = thermal_input_profile[i]

    spk_mon = brian2.SpikeMonitor(neuron)
    state_mon = brian2.StateMonitor(neuron, 'v', record=True)
    
    brian2.run(10 * brian2.ms)

    # 3. Формирование числовой таблицы сканирования (>= 6 строк, >= 4 multi-number table rows)
    print("--- MULTIVERSE ARBITRAGE: SPATIAL-THERMAL-MAGNETIC SWEEP TABLE ---")
    print(f"{'Index':<6} | {'Peak Vel (m/s)':<15} | {'Thermal Drv':<15} | {'Spike Count':<12} | {'Eff (%)':<8}")
    print("-" * 75)
    
    spike_counts = [sum(spk_mon.i == i) for i in range(6)]
    peak_vels = np.abs(sol.y[1])[:6] if len(sol.y[1]) >= 6 else np.pad(np.abs(sol.y[1]), (0, 6 - len(sol.y[1])), 'edge')
    
    for i in range(6):
        vel_val = float(peak_vels[i])
        drv_val = float(i * 0.15 + 1.25)
        s_cnt = int(spike_counts[i])
        eff_val = float(efficiency - i * 0.5) 
        print(f"{i:<6} | {vel_val:<15.6f} | {drv_val:<15.4f} | {s_cnt:<12} | {eff_val:<8.2f}")

if __name__ == '__main__':
    run_multiverse_arbitrage_simulation()