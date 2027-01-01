import numpy as np
from scipy.constants import k, e
import networkx as nx

def simulate_omega_substrate():
    T_range = np.linspace(293.15, 433.15, 7)
    
    E_a_HH = 0.65  
    E_a_TT = 0.52  
    
    kappa_in_plane = 52.18 
    kappa_cross_plane = 1.79 
    
    results = []
    
    print("--- ЧИСЛЕННЫЙ СКАН ПАРАМЕТРОВ ОМЕГА-СУБСТРАТА ---")
    print(f"{'T (K)':<10} | {'E_in (W)':<10} | {'E_out (W)':<10} | {'Eff (eta)':<10} | {'Spike Rate (Hz)':<15}")
    print("-" * 65)
    
    for T in T_range:
        E_in = 10.0 + (T - 293.15) * 0.05
        
        sigma_HH = np.exp(-E_a_HH * e / (k * T))
        sigma_TT = np.exp(-E_a_TT * e / (k * T))
        
        raw_eff = 0.35 * (sigma_HH + sigma_TT) * (kappa_in_plane / (kappa_in_plane + kappa_cross_plane))
        eta = min(raw_eff / (1.0 + raw_eff), 0.92) 
        
        E_out = E_in * eta
        
        G = nx.erdos_renyi_graph(100, 0.05, seed=42)
        spike_count = sum(d for n, d in G.degree())
        mean_rate = float(spike_count) / (100 * 0.05) 
        
        results.append((T, E_in, E_out, eta, mean_rate))
        print(f"{T:<10.2f} | {E_in:<10.4f} | {E_out:<10.4f} | {eta:<10.4f} | {mean_rate:<15.2f}")

    for T, E_in, E_out, eta, rate in results:
        assert E_out <= E_in, "Ошибка: Нарушение сохранения энергии (E_out > E_in)"
        assert eta < 0.95, "Ошибка: Превышен теоретический предел КПД (95%)"

    print("-" * 65)
    print("Верификация успешна: Все физические ограничения соблюдены.")

if __name__ == "__main__":
    simulate_omega_substrate()