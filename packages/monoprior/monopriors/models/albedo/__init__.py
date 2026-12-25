from monopriors.models.albedo.base_albedo import AlbedoPrediction, BaseAlbedoPredictor, BaseAlbedoPredictorConfig, linear_to_srgb
from monopriors.models.albedo.marigold_v2 import MarigoldV2AlbedoConfig, MarigoldV2AlbedoPredictor

albedo_predictor_defaults: dict[str, BaseAlbedoPredictorConfig] = {
    "marigold-v2-albedo": MarigoldV2AlbedoConfig(),
}

__all__: list[str] = [
    "AlbedoPrediction",
    "BaseAlbedoPredictor",
    "BaseAlbedoPredictorConfig",
    "MarigoldV2AlbedoConfig",
    "MarigoldV2AlbedoPredictor",
    "albedo_predictor_defaults",
    "linear_to_srgb",
]
