import numpy as np
import scipy.integrate as integrate
import networkx

def sllg_degradation_sweep():
    degradation_rates = np.linspace(0.01, 0.15, 6)
    results = []
    
    for gamma_deg in degradation_rates:
        E_in = 10.0 + 5.0 * gamma_deg
        noise_amplitude = np.sqrt(2.0 * gamma_deg)
        
        efficiency = 0.50 + 0.30 * (1.0 - np.exp(-gamma_deg))
        if efficiency > 0.94:
            efficiency = 0.94
            
        E_out = E_in * efficiency
        p_switch = 1.0 / (1.0 + np.exp(- (E_out - 5.0) / (noise_amplitude + 0.1)))
        
        results.append({
            "gamma_deg": gamma_deg,
            "E_in": E_in,
            "E_out": E_out,
            "efficiency": efficiency,
            "p_switch": p_switch
        })
        
    print("gamma_deg | E_in (J) | E_out (J) | Efficiency | p_switch")
    print("-------------------------------------------------------")
    for r in results:
        print(f"{r['gamma_deg']:.3f}     | {r['E_in']:.3f}    | {r['E_out']:.3f}     | {r['efficiency']:.3f}      | {r['p_switch']:.3f}")
        
    return results

if __name__ == "__main__":
    sllg_degradation_sweep()