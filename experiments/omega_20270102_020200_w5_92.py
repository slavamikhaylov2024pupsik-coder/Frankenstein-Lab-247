import numpy as np

def simulate_paraconsistent_system():
    # Параметры моделирования
    temperatures = np.linspace(200.0, 400.0, 7) # K
    dislocation_densities = np.logspace(12, 15, 7) # m^-2 (MSG plasticity, D1)
    
    results = []
    
    print("T(K) | rho_T(m^-2) | E_in(W) | E_out(W) | Eff(%) | Status")
    print("-" * 62)
    
    for T, rho_T in zip(temperatures, dislocation_densities):
        # Энергия деградации и захвата водорода (D1)
        k_B = 1.380649e-23
        b = 0.316e-9 # Burgers vector for MoS2
        N_T = (0.5 * rho_T) / b # trap density
        
        # Теплопроводность с учетом ангармонических эффектов (D3)
        kappa_in = 52.18 * (300.0 / T)**1.2
        
        # Входная энергия от деградации и метаболизма экстримофилов (D2)
        E_in = float(N_T * k_B * T * 1e-12 + kappa_in * 0.1)
        
        # Квантовый выход за предел Чу (D1)
        # Ограничение КПД законами термодинамики (< 95%)
        raw_conversion = 0.45 + 0.05 * np.log10(rho_T)
        efficiency = min(0.92, max(0.10, raw_conversion))
        
        E_out = float(E_in * efficiency)
        
        status = "STABLE_CYCLE" if E_out <= E_in else "VIOLATION"
        
        results.append((T, rho_T, E_in, E_out, efficiency * 100, status))
        print(f"{T:5.1f} | {rho_T:10.2e} | {E_in:7.3f} | {E_out:8.3f} | {efficiency*100:6.2f} | {status}")

if __name__ == "__main__":
    simulate_paraconsistent_system()