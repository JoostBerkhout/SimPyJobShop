import os

from pydantic import BaseModel


class BaseConfig(BaseModel):
    """
    Base configuration class for simheuristics.

    Provides frozen, strict validation for configuration objects.
    All config classes should inherit from this base.

    Notes
    -----
    - Frozen: Instances are immutable after creation.
    - Extra forbid: No extra fields allowed beyond defined ones.
    - Strict: Type validation enforced strictly.
    """

    model_config = {
        "frozen": True,
        "extra": "forbid",
        "strict": True,
    }


class RunConfig(BaseConfig):
    """
    Configuration for a simheuristic run.

    Attributes
    ----------
    time_limit : int | float, optional
        Total time budget in seconds for the simheuristic run.
        Default is 10 seconds.
    num_workers : int, optional
        Number of parallel workers for optimization solver.
        Default is the number of available CPUs.
    use_wandb : bool, optional
        Whether to enable Weights & Biases logging.
        Default is False.
    """

    time_limit: int | float = 10
    num_workers: int = os.cpu_count() or 1
    use_wandb: bool = False


# Module-level singleton for default run configuration
DEFAULT_RUN_CONFIG = RunConfig()
