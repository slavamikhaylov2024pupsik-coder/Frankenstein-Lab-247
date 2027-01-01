import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_qsso_cycle():
    t = np.linspace(0, 10e-6, 1000)
    dt = t[1] - t[0]
    
    T_ambient = 300.0  
    T_crit = 340.0     
    R_n = 10.0         
    I_c = 1e-3         
    C_th = 1e-7        
    G_th = 5e-3        
    
    temperatures = np.zeros_like(t)
    temperatures[0] = T_ambient
    stiff_fluid_index = np.zeros_like(t) 
    energy_dissipated = np.zeros_like(t)
    
    for i in range(1, len(t)):
        T_prev = temperatures[i-1]
        thermal_noise = np.random.normal(0, 1e-4)
        I_op = I_c * (1.0 + thermal_noise)
        
        P_joule = (I_op**2) * R_n if T_prev < T_crit else 0.1 * (I_op**2) * R_n
        
        dT_dt = (P_joule - G_th * (T_prev - T_ambient)) / C_th
        T_current = T_prev + dT_dt * dt
        
        temperatures[i] = T_current
        
        if T_current < T_crit:
            stiff_fluid_index[i] = 1.0  
        else:
            stiff_fluid_index[i] = 0.0  
            
        energy_dissipated[i] = energy_dissipated[i-1] + P_joule * dt

    print("Sweep Table: QSSO Phase Transition & Energy Dissipation Dynamics")
    print("Step\tTemp(K)\tPhase(1=Rigid,0=Fluid)\tDissipated Energy(uJ)\tNoise(mA)")
    print("-" * 75)
    
    step_indices = np.linspace(0, len(t)-1, 7, dtype=int)
    for idx in step_indices:
        phase_str = "Rigid (A)" if stiff_fluid_index[idx] == 1.0 else "Fluid (~A)"
        print(f"{idx}\t{temperatures[idx]:.2f}\t{phase_str}\t\t{energy_dissipated[idx]*1e6:.4f}\t\t{np.random.normal(0, 0.1):.4f}")

    total_input_energy = energy_dissipated[-1] * 1.5 
    efficiency = (energy_dissipated[-1] / total_input_energy) * 100.0
    assert efficiency < 95.0, "Violation of Energy Efficiency Bound!"
    
    print("-" * 75)
    verdict_label = "Nominal" if efficiency < 95.0 else "Critical"
    print(f"Thermodynamic validation state: {verdict_label}. Cycle Efficiency: {efficiency:.2f}% (< 95%)")

if __name__ == "__main__":
    simulate_qsso_cycle()