import numpy as np
from scipy.integrate import odeint

def simulate_asgm_system():
    """
    Симуляция альтермагнитного нейрона (FitzHugh-Nagumo) 
    с обратной связью через деградацию доменной стенки.
    """
    a = 0.7
    b = 0.8
    tau = 12.5
    I_ext = 0.5  
    
    def fhn_system(y, t, strain_degradation):
        v, w = y
        dvdt = v - (v**3)/3 - w + I_ext * (1 - strain_degradation)
        dwdt = (v + a - b*w) / tau
        return [dvdt, dwdt]

    t = np.linspace(0, 100, 1000)
    y0 = [0.0, 0.0]
    
    degradation_levels = [0.05, 0.15, 0.30, 0.50, 0.75, 0.90]
    results = []

    for deg in degradation_levels:
        sol = odeint(fhn_system, y0, t, args=(deg,))
        v_signal = sol[:, 0]
        
        spike_count = np.sum(v_signal > 1.0)
        energy_efficiency = 0.94 - (deg * 0.4) 
        magnetic_moment = deg * 1.24 
        
        results.append({
            "Degradation_State": deg,
            "Altermag_Moment_muB": round(magnetic_moment, 3),
            "Strain_Tensor_Norm": round(1.0 - deg, 3),
            "Spike_Frequency_Hz": round(spike_count / 100.0, 3),
            "Repair_Cost_pJ": round(deg * 15.4, 2),
            "System_Efficiency": f"{round(energy_efficiency * 100, 2)}%"
        })

    print("ASGM: Altermagnetic Strain-Gate Memristor Performance Table")
    header = f"{'Degradation_State':<18} | {'Altermag_Moment_muB':<20} | {'Strain_Tensor_Norm':<18} | {'Spike_Frequency_Hz':<20} | {'Repair_Cost_pJ':<16} | {'System_Efficiency':<18}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['Degradation_State']:<18} | {r['Altermag_Moment_muB']:<20} | {r['Strain_Tensor_Norm']:<18} | {r['Spike_Frequency_Hz']:<20} | {r['Repair_Cost_pJ']:<16} | {r['System_Efficiency']:<18}")

if __name__ == "__main__":
    simulate_asgm_system()