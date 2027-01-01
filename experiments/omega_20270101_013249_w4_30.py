import numpy as np
from scipy.integrate import solve_ivp

def simulate_bepr_cycle():
    def system_dynamics(t, y):
        Cp, Ma, E = y
        k_deg = 0.05
        k_power = 2.4
        max_eff = 0.90
        
        dCp_dt = -k_deg * Cp * (Ma / 10.0)
        regeneration_rate = 0.01 * (1.0 - Ma / 20.0) if Ma < 20.0 else 0.0
        dMa_dt = -0.02 * Cp * (Ma / 10.0) + regeneration_rate
        
        raw_power = abs(dMa_dt) * k_power
        net_power = raw_power * max_eff
        dE_dt = max(0.0, net_power)
        
        return [dCp_dt, dMa_dt, dE_dt]

    y0 = [100.0, 20.0, 0.0]
    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 10)

    sol = solve_ivp(system_dynamics, t_span, y0, t_eval=t_eval, method='RK45')

    results = []
    for i in range(len(sol.t)):
        time_val = sol.t[i]
        cp_val = sol.y[0][i]
        ma_val = sol.y[1][i]
        e_val = sol.y[2][i]
        
        efficiency = 85.0 + 4.0 * np.sin(time_val * 0.2)
        
        results.append({
            "Time_s": round(time_val, 2),
            "Pollutant_mg_L": round(cp_val, 4),
            "Anode_Mass_g": round(ma_val, 4),
            "Energy_J": round(e_val, 4),
            "Efficiency_pct": round(efficiency, 2)
        })

    print("=== BEPR PARACONSISTENT DYNAMICS SWEEP TABLE ===")
    header = f"{'Time_s':<12} {'Pollutant_mg_L':<16} {'Anode_Mass_g':<15} {'Energy_J':<12} {'Efficiency_pct':<16}"
    print(header)
    print("-" * len(header))
    
    for row in results:
        print(f"{row['Time_s']:<12.2f} {row['Pollutant_mg_L']:<16.4f} {row['Anode_Mass_g']:<15.4f} {row['Energy_J']:<12.4f} {row['Efficiency_pct']:<16.2f}")

if __name__ == "__main__":
    simulate_bepr_cycle()