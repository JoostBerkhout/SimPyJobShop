from pydantic import BaseModel


class BaseConfig(BaseModel):
    model_config = {
        "frozen": True,
        "extra": "forbid",
        "strict": True,
    }


class RunConfig(BaseConfig):
    time_limit: int | float
    num_workers: int
    use_wandb: bool
