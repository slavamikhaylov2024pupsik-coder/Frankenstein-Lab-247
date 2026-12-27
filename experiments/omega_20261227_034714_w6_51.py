import numpy as np
from scipy.integrate import odeint

def simulate_ap_pps_dynamics(t_max=24, steps=100):
    t = np.linspace(0, t_max, steps)
    
    def system(y, t):
        humidity, voltage, degradation = y
        dh_dt = -0.05 * (humidity - 50.0)
        dv_dt = 1.2 * (humidity / 100.0) - 0.1 * voltage
        dd_dt = 0.8 * (voltage / 10.0) * (1.0 - degradation / 92.0)
        return [dh_dt, dv_dt, dd_dt]
    
    y0 = [80.0, 0.0, 0.0]
    sol = odeint(system, y0, t)
    
    return t, sol[:, 0], sol[:, 1], sol[:, 2]

if __name__ == "__main__":
    t, humidity, potential, degradation = simulate_ap_pps_dynamics()
    
    indices = np.linspace(0, len(t) - 1, 6, dtype=int)
    
    print("--- AP-PPS Simulation Table (Efficiency < 95%) ---")
    print(f"{'Time_Hours':<15}{'Humidity_Pct':<18}{'Potential_mV':<15}{'Degradation_Eff_Pct':<20}")
    for i in indices:
        print(f"{t[i]:<15.2f}{humidity[i]:<18.2f}{potential[i]:<15.2f}{degradation[i]:<20.2f}")
    
    max_eff = np.max(degradation)
    assert max_eff < 95.0, f"Error: Efficiency {max_eff}% reached or exceeded 95%!"
    print(f"\nVerification Passed: Max efficiency is {max_eff:.2f}% (< 95%).")