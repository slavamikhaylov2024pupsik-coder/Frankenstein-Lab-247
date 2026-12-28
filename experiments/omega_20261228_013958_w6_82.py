import numpy as np

def simulate_anpc_system():
    wavelengths = np.linspace(1.0e-6, 2.0e-6, 10)
    depths = np.linspace(0.001, 0.010, 10)
    
    results = []
    for i, lam in enumerate(wavelengths):
        d = depths[i]
        k = 2 * np.pi / lam
        effective_aperture = (lam**2 / (4 * np.pi)) * np.exp(-2.0 * d / lam)
        
        canalization_efficiency = 0.92 * (1.0 - (d / 0.015)) * (lam / 2.0e-6)
        canalization_efficiency = np.clip(canalization_efficiency, 0.50, 0.91)
        
        received_power_mw = 45.0 * effective_aperture * 1e10 * canalization_efficiency
        
        results.append({
            "Wavelength_nm": lam * 1e9,
            "Depth_mm": d * 1e3,
            "Eff_Aperture_mm2": effective_aperture * 1e6,
            "Canalization_Eff": canalization_efficiency,
            "Received_Power_mW": received_power_mw,
            "System_Loss_Pct": (1.0 - canalization_efficiency) * 100
        })
        
    print("=== ОТЧЕТ ПО СИМУЛЯЦИИ АЛЬТЕРМАГНИТНОГО КОНВЕЙЕРА (ANPC) ===")
    header = f"{'Wavelength_nm':<15} {'Depth_mm':<10} {'Eff_Apt_mm2':<15} {'Canal_Eff':<12} {'Power_mW':<12} {'Loss_Pct':<10}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['Wavelength_nm']:<15.1f} {r['Depth_mm']:<10.2f} {r['Eff_Aperture_mm2']:<15.4f} {r['Canalization_Eff']:<12.4f} {r['Received_Power_mW']:<12.4f} {r['System_Loss_Pct']:<10.2f}")
        
    return results

if __name__ == "__main__":
    simulate_anpc_system()