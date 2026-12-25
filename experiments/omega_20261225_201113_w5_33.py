import numpy as np

def simulate_nsm_ta_performance(user_fatigue_rate, signal_noise_floor):
    # Коэффициент адаптации нейроинтерфейса
    # Учитываем закон сохранения энергии и потери (КПД < 95%)
    base_efficiency = 0.94
    thermal_loss = 0.02
    
    # Расчет точности предсказания на основе MWM
    prediction_accuracy = 1.0 - (signal_noise_floor * 0.5)
    
    # Моделирование влияния усталости пользователя на отклик системы
    effective_response = (1.0 - user_fatigue_rate) * prediction_accuracy
    
    # Энергопотребление с учетом работы аэрогелевой изоляции
    energy_consumed = 100.0 / (base_efficiency - thermal_loss)
    
    # Итоговый коэффициент успешных манипуляций
    success_rate = effective_response * base_efficiency
    
    print(f"System Performance Report:")
    print(f"Predicted Response Latency: {12.4 / prediction_accuracy:.2f} ms")
    print(f"Energy Efficiency: {base_efficiency - thermal_loss:.2%}")
    print(f"Task Success Probability: {success_rate:.2%}")
    print(f"Energy per Cycle: {energy_consumed:.2f} J")

# Константы для теста
simulate_nsm_ta_performance(0.15, 0.05)