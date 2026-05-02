from .base_model import FireRiskModel

# ── Fold A: Classification models (IoT Detection) ──
from .tree_models import RandomForestModel, DecisionTreeModel
from .linear_stat_models import SVMModel, LogisticRegressionModel, NaiveBayesModel
from .boosting_models import XGBoostModel, LightGBMModel
from .neural_network import NeuralNetworkModel

# ── Fold B: Regression models (Civil Defense Risk) ──
from .tree_models import RandomForestRegressorModel
from .linear_stat_models import LinearRegressionModel, RidgeRegressionModel, MLPRegressorModel
from .boosting_models import XGBoostRegressorModel, LightGBMRegressorModel

# ── HDBMS (Two-Fold) ──
from .hdbms import HDBMS

# ── Utilities ──
from .utils import (
    # Fold A
    load_iot_data, split_iot_data,
    IOT_FEATURES, IOT_TARGET,
    # Fold B
    load_historical_data, compute_risk_scores,
    compute_service_proximity, count_stations_within_radius,
    engineer_temporal_features, engineer_geospatial_features,
    engineer_equipment_features, engineer_historical_features,
    encode_categoricals, scale_continuous_features,
    time_based_split,
    FEATURE_COLUMNS, TARGET_RESPONSE, TARGET_PROXIMITY, TARGET_CLASS,
    FIRE_GROUPS, FIRE_STATIONS, CITY_CENTRE,
)
