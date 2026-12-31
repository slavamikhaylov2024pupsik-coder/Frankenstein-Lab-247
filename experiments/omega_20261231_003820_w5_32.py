import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_system():
    # Parameters for Cauer ladder (D1) and Energy Harvesting
    R_th = 1.2
    C_th = 0.5
    T_ambient = 298.15 # Kelvin
    
    # Efficiency of topological energy harvesting (thermo-electric conversion from Fermi arcs)
    eta_max = 0.94 
    
    # Degradation-based power generation constant (A -> non-A cycle)
    k_deg = 0.005 # Rate of "useful" degradation
    
    def system_dynamics(y, t, power_in):
        T_junction = y[0]
        E_harvested = eta_max * (T_junction - T_ambient) * k_deg
        dTdt = (power_in - (T_junction - T_ambient) / R_th - E_harvested) / C_th
        return [dTdt]

    # Simulation space
    time = np.linspace(0, 100, 100)
    power_steps = [1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    
    results = []
    
    for p_in in power_steps:
        sol = odeint(system_dynamics, [T_ambient], time, args=(p_in,))
        t_final = sol[-1][0]
        
        q_dissipated = (t_final - T_ambient) / R_th
        p_harvested = eta_max * (t_final - T_ambient) * k_deg
        entropy_gen = p_in / t_final
        
        energy_balance = p_in - (p_harvested + q_dissipated)
        
        results.append({
            "P_in(W)": p_in,
            "T_final(K)": round(t_final, 2),
            "P_harvest(W)": round(p_harvested, 4),
            "Q_loss(W)": round(q_dissipated, 4),
            "Entropy_Gen": round(entropy_gen, 6),
            "E_Balance_Err": round(energy_balance, 6)
        })
        
    return results

if __name__ == "__main__":
    results = simulate_system()
    
    print("--- THERMO-TOPOLOGICAL INTERFACE EQUILIBRIUM SWEEP ---")
    headers = ["P_in(W)", "T_final(K)", "P_harvest(W)", "Q_loss(W)", "Entropy_Gen", "E_Balance_Err"]
    print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<14} {headers[3]:<12} {headers[4]:<15} {headers[5]:<15}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['P_in(W)']:<10.1f} {r['T_final(K)']:<12.2f} {r['P_harvest(W)']:<14.4f} {r['Q_loss(W)']:<12.4f} {r['Entropy_Gen']:<15.6f} {r['E_Balance_Err']:<15.6f}")
    
    p_in_arr = np.array([r["P_in(W)"] for r in results])
    p_har_arr = np.array([r["P_harvest(W)"] for r in results])
    max_eff = (p_har_arr / p_in_arr).max()
    
    if max_eff < 0.95:
        pass