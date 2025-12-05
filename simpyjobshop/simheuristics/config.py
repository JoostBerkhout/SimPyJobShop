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

    Parameters
    ----------
    time_limit : int | float
        Total time budget in seconds for the simheuristic run.
    num_workers : int
        Number of parallel workers for optimization solver.
    use_wandb : bool
        Whether to enable Weights & Biases logging.
    """

    time_limit: int | float
    num_workers: int
    use_wandb: bool
