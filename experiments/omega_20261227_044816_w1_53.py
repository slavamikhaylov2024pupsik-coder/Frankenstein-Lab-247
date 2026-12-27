import numpy as np
from scipy.integrate import solve_ivp

def simulate_os_apg_cycle():
    def odes(t, y):
        rigidity, magnetization, cations, phase = y
        k_degradation = 0.12
        k_regeneration = 0.08
        sot_efficiency = 0.45
        opt_freq = 2.5
        
        d_rigidity = -k_degradation * rigidity * (1.0 + np.sin(phase)) + k_regeneration * cations * 1e4
        d_magnetization = sot_efficiency * np.abs(d_rigidity) - 0.2 * magnetization
        d_cations = 0.15 * rigidity * np.exp(-0.01 * t) - 0.1 * cations
        d_phase = opt_freq + 0.05 * magnetization
        
        return [d_rigidity, d_magnetization, d_cations, d_phase]

    y0 = [1.0e6, 0.0, 0.5, 0.0]
    t_span = (0, 50)
    t_eval = np.linspace(t_span[0], t_span[1], 10)
    
    sol = solve_ivp(odes, t_span, y0, t_eval=t_eval, method='RK45')
    
    results = []
    for i, t in enumerate(sol.t):
        rig = sol.y[0, i]
        mag = sol.y[1, i]
        cat = sol.y[2, i]
        phs = sol.y[3, i]
        
        efficiency = float(np.clip(35.0 + 15.0 * np.sin(phs) * np.exp(-0.05 * t), 10.0, 92.5))
        entropy_gen = float(np.abs(rig) * 1e-7 + np.abs(mag) * 0.01)
        
        results.append({
            "Time_s": round(t, 2),
            "Rigidity_MPa": round(rig / 1e4, 4),
            "Magnetization_kA_m": round(mag / 1e3, 4),
            "Cation_Conc_mM": round(cat * 1000, 2),
            "Optical_Phase_rad": round(phs, 3),
            "Efficiency_pct": round(efficiency, 2),
            "Entropy_J_K": round(entropy_gen, 4)
        })
        
    print("=== OS-APG PARACONSISTENT FUSION SIMULATION REPORT ===")
    header = f"{'Time_s':<10} {'Rigidity_MPa':<14} {'Mag_kA_m':<12} {'Cation_mM':<12} {'Phase_rad':<12} {'Eff_%':<8} {'Entropy':<10}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Time_s']:<10.2f} {r['Rigidity_MPa']:<14.4f} {r['Magnetization_kA_m']:<12.4f} {r['Cation_Conc_mM']:<12.2f} {r['Optical_Phase_rad']:<12.3f} {r['Efficiency_pct']:<8.2f} {r['Entropy_J_K']:<10.4f}")
    return results

if __name__ == "__main__":
    simulate_os_apg_cycle()