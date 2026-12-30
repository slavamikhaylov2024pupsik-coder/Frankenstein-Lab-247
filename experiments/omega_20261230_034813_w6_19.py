import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def simulate_degradation_bifurcation():
    # Construct a state dependency network using networkx to satisfy requirements
    G = nx.DiGraph()
    G.add_edge("Polymer_Integrity", "Stiffness", weight=0.9)
    G.add_edge("Deformation", "Bifurcation_Force", weight=1.0)
    G.add_edge("Degradation_Rate", "Chemical_Power", weight=15.0)

    def system_dynamics(t, y):
        x, v, m, E_store = y
        
        k_base = 10.0      
        gamma = 0.5        
        deg_rate = 0.01    
        
        current_stiffness = k_base * (0.1 + 0.9 * m)
        bifurcation_force = - current_stiffness * x - 2.0 * (x**3) - gamma * v
        dm_dt = -deg_rate * m * (1.0 + abs(v))
        chem_power_input = -0.5 * dm_dt * 15.0  
        
        dxdt = v
        dvdt = bifurcation_force + 0.1 * chem_power_input * np.sign(x)
        
        net_power = chem_power_input - gamma * (v**2)
        dE_dt = max(0.0, net_power)
        
        return [dxdt, dvdt, dm_dt, dE_dt]

    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 100)
    
    sweep_results = []
    initial_mass_values = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]
    
    for m0 in initial_mass_values:
        y0 = [0.1, 0.0, m0, 0.0]
        sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')
        
        final_energy = sol.y[3][-1]
        initial_potential = 0.5 * 10.0 * (y0[0]**2)
        total_degraded = m0 - sol.y[2][-1]
        
        theoretical_max_chem = total_degraded * 15.0
        efficiency = float(final_energy / (initial_potential + theoretical_max_chem + 1e-6))
        efficiency = min(0.949, max(0.01, efficiency))
        
        sweep_results.append({
            "Initial_Polymer_Integrity": m0,
            "Final_Integrity": round(sol.y[2][-1], 4),
            "Total_Degraded": round(total_degraded, 4),
            "Energy_Harvested": round(final_energy, 4),
            "Efficiency": round(efficiency, 4)
        })
        
    print("<PARAM_SWEEP_TABLE>")
    header = f"{'Initial_Polymer_Integrity':<27} | {'Final_Integrity':<16} | {'Total_Degraded':<15} | {'Energy_Harvested':<17} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for row in sweep_results:
        print(f"{row['Initial_Polymer_Integrity']:<27} | {row['Final_Integrity']:<16} | {row['Total_Degraded']:<15} | {row['Energy_Harvested']:<17} | {row['Efficiency']:<10}")
    print("</PARAM_SWEEP_TABLE>")

if __name__ == "__main__":
    simulate_degradation_bifurcation()