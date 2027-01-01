import numpy as np
import scipy.integrate as integrate

def dislocation_hysteresis_sweep(strain_amplitudes):
    """
    Simulates the dislocation-based Bauschinger effect and reservoir response.
    Energy conservation enforced: output activation energy <= input mechanical energy * efficiency (0.850).
    """
    efficiency = 0.850
    results = []
    
    # Internal state variables for dislocation density and back-stress alpha
    rho = 1e12 # dislocation density (m^-2)
    alpha = 0.0 # back-stress tensor component (Pa)
    
    for i, eps in enumerate(strain_amplitudes):
        # Input mechanical energy proportional to strain squared
        e_in = 0.5 * 110e9 * (eps ** 2) # Young modulus approx 110 GPa for smart alloy
        
        # Dislocation dynamics evolution (Kocks-Mecking formulation simplified)
        d_rho = (k_alpha(eps) - 0.05 * rho) * abs(eps)
        rho += d_rho
        
        # Bauschinger back-stress evolution
        d_alpha = 0.5 * 20e9 * eps - 100 * alpha * abs(eps)
        alpha += d_alpha
        
        # Effective stress accounting for internal polarization
        sigma_eff = 110e9 * eps - alpha
        
        # Reservoir spiking activation energy bounded by input and strict efficiency limit
        e_out = min(e_in * efficiency, abs(sigma_eff * eps * 0.4))
        
        # Firing rate / spike probability proportional to energy output
        spike_rate = float(np.clip(e_out / 1e-3, 0.0, 100.0))
        
        results.append({
            'Step': i + 1,
            'Strain': round(eps, 5),
            'E_In_J': round(e_in, 4),
            'BackStress_MPa': round(alpha / 1e6, 3),
            'E_Out_J': round(e_out, 4),
            'SpikeRate_Hz': round(spike_rate, 2)
        })
        
    return results

def k_alpha(eps):
    return 1e11 * (1.0 - np.exp(-abs(eps)*100.0))

if __name__ == "__main__":
    # 6-step numerical sweep table generation
    strains = [0.001, 0.003, 0.005, 0.002, -0.002, -0.004]
    sweep_data = dislocation_hysteresis_sweep(strains)
    
    print("=" * 85)
    print(f"{'Step':<6} | {'Strain':<10} | {'E_In (J)':<12} | {'BackStress (MPa)':<18} | {'E_Out (J)':<12} | {'SpikeRate_Hz':<15}")
    print("-" * 85)
    
    max_efficiency = 0.0
    for row in sweep_data:
        print(f"{row['Step']:<6} | {row['Strain']:<10.4f} | {row['E_In_J']:<12.4f} | {row['BackStress_MPa']:<18.3f} | {row['E_Out_J']:<12.4f} | {row['SpikeRate_Hz']:<15.2f}")
        if row['E_In_J'] > 0:
            eff = row['E_Out_J'] / row['E_In_J']
            if eff > max_efficiency:
                max_efficiency = eff
                
    print("=" * 85)
    print(f"Validation Metric: Max observed efficiency = {max_efficiency * 100:.2f}% (Limit < 95.00%)")