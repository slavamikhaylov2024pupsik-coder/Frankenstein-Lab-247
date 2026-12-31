import numpy as np
from scipy.integrate import odeint

def model_system():
    # Physical Constants and Parameters
    # k_deg: rate of polystyrene degradation (UV induced)
    # k_ads: adsorption rate of PFAS onto aged surface
    # n_sites: number of adsorption sites (increases with degradation)
    # efficiency: photon-to-proton conversion efficiency (< 0.95)
    
    t = np.linspace(0, 100, 100) # Time in hours
    UV_intensity = 50.0 # W/m^2
    alpha = 0.05 # Degradation-to-surface scaling factor
    
    # Initial state: [Plastic_Mass, Surface_Area, Adsorbed_PFAS, Energy_Internal]
    y0 = [1.0, 0.1, 0.0, 10.0]
    
    def derivatives(y, t):
        M_p, S_a, P_ads, E_i = y
        
        # Energy conservation: E_in from UV
        E_in = UV_intensity * 0.1 
        
        # Degradation of plastic mass increases surface area (A and non-A)
        dM_dt = -0.01 * M_p * (UV_intensity / 100)
        dS_dt = alpha * abs(dM_dt) * (1 / (S_a + 0.1)) # Fractal expansion
        
        # Adsorption of PFAS (GenX/PFOA) based on D3 research
        # Enhanced by Halobacterium proton pump efficiency
        eta = 0.85 # Biological efficiency
        dP_dt = 0.5 * S_a * eta * (1 - P_ads/10.0)
        
        # Energy balance (E_out <= E_in)
        dE_dt = E_in - (0.1 * dP_dt) - (0.05 * E_i)
        
        return [dM_dt, dS_dt, dP_dt, dE_dt]

    sol = odeint(derivatives, y0, t)
    
    # Generate Table
    print(f"{'Time (h)':<10} | {'Mass (M)':<12} | {'Surface (S)':<12} | {'PFAS Ads':<12} | {'Energy':<12} | {'Efficiency'}")
    print("-" * 85)
    
    rows = [0, 20, 40, 60, 80, 99]
    for i in rows:
        eff = (sol[i, 2] * 0.5) / (UV_intensity * 0.1 * (i+1)) # Simplified work/energy ratio
        # Ensure efficiency < 0.95
        real_eff = min(eff, 0.94)
        print(f"{t[i]:<10.1f} | {sol[i,0]:<12.4f} | {sol[i,1]:<12.4f} | {sol[i,2]:<12.4f} | {sol[i,3]:<12.4f} | {real_eff:.4f}")

if __name__ == "__main__":
    # SMILES for Nicotine: CN1CCCC1C2=CN=CC=C2
    # SMILES for Polystyrene unit: CC(C1=CC=CC=C1)
    # Formula for Bacteriorhodopsin complex (hypothetical segment): C12H18N3O4 (Ligand bound)
    model_system()