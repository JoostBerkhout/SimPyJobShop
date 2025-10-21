from pyjobshop import Job, SetupTime, Task
from simpyjobshop.DiscreteRV import DiscreteRV


class RandomEntity:
    """
    Represents a PyJobShop entity and its random & constant attributes. It
    allows to set realizations of random attributes in the PyJobShop entity.

    Attributes
    ----------
    entity
        A PyJobShop entity whose attributes should be randomized.
    distributions
        Maps entity's attribute names to their distributions.
    constants
        Maps entity's attribute names to their constant values.
    """

    def __init__(
        self,
        entity: Job | Task | SetupTime,
        distributions: dict[str, DiscreteRV],
        constants: dict[str, int | str],
    ):
        self.entity = entity
        self.distributions = distributions
        self.constants = constants

    def __eq__(self, other: object) -> bool:
        """
        Checks equality between two RandomEntity objects.
        """
        if not isinstance(other, RandomEntity):
            raise TypeError(f"Cannot compare RandomEntity with {type(other)}.")
        same_entity = self.entity == other.entity
        same_dists = self.distributions == other.distributions
        same_consts = self.constants == other.constants
        return same_entity and same_dists and same_consts

    def set_mean_values(self):
        """
        Assigns int-casted mean values to all entity values.
        """
        self._apply(lambda dist: dist.mean())

    def set_quantiles(self, p: float):
        """
        Assigns int-casted p-quantile values to all entity values.
        """
        self._apply(lambda dist: dist.ppf(p))

    def set_random_values(self):
        """
        Assigns int-casted random values to all entity values.
        """
        self._apply(lambda dist: dist.rvs()[0])

    def reset_rngs(self):
        """
        Resets the random number generators (RNGs) of all distributions.
        """
        for dist in self.distributions.values():
            dist.reset_rng()

    def _apply(self, func):
        """
        Applies a function to all distributions and assigns the results
        to all corresponding entity values after casting it to an int.
        """
        for key, dist in self.distributions.items():
            fun_result = int(func(dist))
            private_key = "_" + key
            setattr(self.entity, private_key, fun_result)


class RandomJob(RandomEntity):
    """Wrapper for a PyJobShop Job with random attributes."""

    def __init__(
        self,
        job: Job,
        distributions: dict[str, DiscreteRV],
        constants: dict[str, int | str],
    ):
        super().__init__(job, distributions, constants)


class RandomTask(RandomEntity):
    """Wrapper for a PyJobShop Task with random attributes."""

    def __init__(
        self,
        task: Task,
        distributions: dict[str, DiscreteRV],
        constants: dict[str, int | str],
    ):
        super().__init__(task, distributions, constants)


class RandomSetupTime(RandomEntity):
    """Wrapper for a PyJobShop SetupTime with random attributes."""

    def __init__(
        self,
        setup_time: SetupTime,
        distributions: dict[str, DiscreteRV],
        constants: dict[str, int | str],
    ):
        super().__init__(setup_time, distributions, constants)
