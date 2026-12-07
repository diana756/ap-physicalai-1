
"""Общий конфиг среды и RSL-RL для PandaPickCube."""

from mujoco_playground.config import manipulation_params

ENV_NAME = "PandaPickCube"

# Гиперпараметры сети
ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0


def build_runner_cfg(obs_size, normalize_obs=True) -> dict:
    """Строит конфиг OnPolicyRunner для RSL-RL 6.0.0."""

    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()

    cfg.pop("policy", None)
    cfg.pop("empirical_normalization", None)

    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "obs_normalization": normalize_obs,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
            "std_range": (0.05, 1.0) if normalize_obs else (1e-6, 1e6),
        },
    }

    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "obs_normalization": normalize_obs,
    }

    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {
            "actor": ["state"],
            "critic": ["privileged_state"],
        }
    else:
        cfg["obs_groups"] = {
            "actor": ["state"],
            "critic": ["state"],
        }

    return cfg
