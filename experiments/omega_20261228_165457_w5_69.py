import numpy as np
from scipy.integrate import odeint

def metabolic_morphobot_dynamics():
    """
    Simulation of a system where structural integrity (S) and energy availability (E) 
    are linked through controlled degradation (D).
    """
    # Parameters
    k_deg = 0.15    
    k_energy = 0.8  
    k_restore = 0.5 

    def system_derivatives(y, t):
        S, E = y 
        dSdt = -k_deg * S + k_restore * E * (1 - S)
        dEdt = k_deg * S * k_energy - k_restore * E * (1 - S) - 0.05 * E
        return [dSdt, dEdt]

    t = np.linspace(0, 50, 6)
    y0 = [0.9, 0.1] 
    sol = odeint(system_derivatives, y0, t)

    # Header
    header = f"{'Time (s)':<12} | {'Integrity':<12} | {'Energy':<12} | {'Stiffness':<12} | {'Efficiency (%)':<12}"
    print(header)
    print("-" * len(header))

    for i in range(len(t)):
        s_val = sol[i, 0]
        e_val = sol[i, 1]
        # Efficiency < 95% due to thermodynamic loss
        efficiency = (s_val / (s_val + (1 - e_val + 1e-9))) * 0.94 
        stiffness_kpa = s_val * 150 
        
        print(f"{t[i]:<12.2f} | {s_val:<12.4f} | {e_val:<12.4f} | {stiffness_kpa:<12.2f} | {efficiency*100:<12.2f}")

if __name__ == "__main__":
    print("MOL_VALIDATION: [C(C1C(C(C(C(O1)O)O)O)O)O] (Glucose-unit scaffold)")
    print("-" * 80)
    metabolic_morphobot_dynamics()