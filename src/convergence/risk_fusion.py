def fuse_risk(sensor_prob: float, historical_score: float,
              w_sensor: float = 0.35, w_history: float = 0.65) -> float:
    """
    Weighted fusion of IoT sensor probability and historical risk score.
    
    sensor_prob: 0–1 from Fold A (IoT edge model probability)
    historical_score: 0–10 from Fold B (Historical Civil Defense model)
    
    Returns:
    Fused risk score on a 0-1 probability scale.
    """
    # Normalize historical score to 0-1 probability scale
    history_prob = historical_score / 10.0
    
    # Calculate weighted fusion
    fused_risk = (w_sensor * sensor_prob) + (w_history * history_prob)
    
    # Ensure it's bounded between 0 and 1
    return max(0.0, min(1.0, fused_risk))

def get_risk_status(fused_risk: float) -> str:
    """Maps fused risk probability to discrete alert statuses."""
    if fused_risk >= 0.50:
        return 'High'
    elif fused_risk >= 0.30:
        return 'Medium'
    else:
        return 'Low'
