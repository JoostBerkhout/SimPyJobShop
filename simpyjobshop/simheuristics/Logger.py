import time
from typing import Any


class Logger:
    """Simple run logger with optional Weights & Biases integration.

    Parameters
    ----------
    use_wandb : bool
        Initialize and log to Weights & Biases if True.
    run_name : str | None
        Optional name for the run; timestamp-based if None.
    wandb_kwargs : dict[str, Any] | None
        Extra keyword args forwarded to `wandb.init` (project, entity, etc.).

    Attributes
    ----------
    events : list[tuple[float, str]]
        Logged (time_since_start, message) tuples in order.
    run_name : str
        The effective run name.
    start_time : float
        Epoch timestamp marking run start.
    use_wandb : bool
        Whether WandB logging is active.
    """

    def __init__(
        self,
        use_wandb: bool,
        run_name: str | None = None,
        wandb_kwargs: dict[str, Any] | None = None,
    ):
        self.use_wandb = use_wandb
        self.events: list[tuple[float, str]] = []
        self.run_name = run_name or f"run_{int(time.time())}"
        self._wandb_kwargs = wandb_kwargs or {}

        if self.use_wandb:
            self.init_wandb()

        # Start time is set after potential wandb init
        self.start_time = time.time()

    def init_wandb(self) -> None:
        """Initialize WandB if available, else disable it.

        Notes
        -----
        Sets `use_wandb` to False if `wandb` is not installed.
        """
        try:
            import wandb  # type: ignore

            wandb.init(name=self.run_name, **self._wandb_kwargs)
        except ImportError:
            self.use_wandb = False
            self.events.append((0.0, "wandb not installed; disabled."))

    @property
    def time_spent(self) -> float:
        """Elapsed seconds since run start."""
        return time.time() - self.start_time

    def log_metric(self, name: str, value: float | int | bool):
        """Log a single scalar metric to WandB (if enabled) or else as event.

        Parameters
        ----------
        name : str
            Metric name.
        value : float | int | bool
            Scalar metric value.
        """
        if self.use_wandb:
            import wandb

            wandb.log({"Time (in seconds)": self.time_spent, name: value})
        else:
            self.log_event(f"Metric: {name} = {value} (wandb disabled)")

    def log_event(self, msg: str):
        """Record a textual event with timestamp.

        Parameters
        ----------
        msg : str
            Event description.
        """
        self.events.append((self.time_spent, msg))

    def report_events(self) -> str:
        """Return the logged events as a single formatted string."""
        header = "Time (s) | Event"
        lines = [header]
        for ts, msg in self.events:
            lines.append(f"{ts:.3f} | {msg}")
        return "\n".join(lines) + "\n"

    def save_events(self, path: str | None = None):
        """Save logged events to a text file.

        Parameters
        ----------
        path : str | None
            Output filepath; defaults to '<run_name>_events.log'.
        """
        path = path or f"{self.run_name}_events.log"
        content = self.report_events()
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    def finish_wandb(self):
        """Finishes wandb run if active."""
        if self.use_wandb:
            import wandb

            wandb.finish()
            self.use_wandb = False
