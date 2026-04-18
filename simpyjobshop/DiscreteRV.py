import numpy as np
from scipy.stats import bernoulli, poisson, rv_discrete
from scipy.stats._distn_infrastructure import rv_frozen, rv_sample

# TODO: Add general distributions scipy?
# TODO: Renaming to RandomVariable? Assuming that everything is discrete
# TODO: Add correlated RV.


class DiscreteRV:
    """
    Base class for discrete random variables with seeded RNG support.

    Attributes
    ----------
    distribution : rv_discrete
        A discrete random variable distribution from scipy.stats.
    seed : int
        The seed used to initialize the random number generator.
    rng : np.random.Generator
        A dedicated random number generator for reproducibility.
    """

    def __init__(self, distribution: rv_discrete, seed: int = 0) -> None:
        """
        Initializes the discrete random variable.

        Parameters
        ----------
        distribution : rv_discrete
            The discrete distribution (e.g., poisson, binomial).
        seed : int, optional
            The seed for the random number generator. Defaults to 0.
        """
        self.distribution = distribution
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __eq__(self, other) -> bool:
        """
        Determine whether two DiscreteRV instances are equal.

        Two DiscreteRV instances are considered equal if:
        1. Their underlying probability distributions are the same
           (checked via ``DiscreteRV.same_distribution``).
        2. They were initialized with the same random seed.
        3. Their random number generators are in the same internal state.

        Parameters
        ----------
        other : object
            The object to compare against. Must be an instance of
            ``DiscreteRV`` to be considered for equality.

        Returns
        -------
        bool
            True if both objects represent the same random variable,
            False otherwise.

        Notes
        -----
        - Distribution equality is checked structurally (type, parameters,
          support), not by object identity.
        - RNG state equality ensures reproducibility: two DiscreteRV instances
          that have generated different numbers will not be equal, even if
          their distributions and seeds match.
        """
        if not isinstance(other, DiscreteRV):
            return False
        dist1, dist2 = self.distribution, other.distribution
        dist_eq = DiscreteRV.same_distribution(dist1, dist2)
        seed_eq = self.seed == other.seed
        rng_eq = self.rng.bit_generator.state == other.rng.bit_generator.state
        return dist_eq and seed_eq and rng_eq

    @staticmethod
    def same_distribution(rv1: rv_discrete, rv2: rv_discrete) -> bool:
        """
        Compare two SciPy discrete random variables for equality.

        This checks whether both distributions are of the same type and
        have identical parameter values or support.

        Parameters
        ----------
        rv1, rv2 : rv_discrete
            The two distributions to compare. Each may be either:
            - A frozen SciPy distribution, e.g. `scipy.stats.poisson(mu=5)`, or
            - A custom one via `rv_discrete(values=(xk, pk))`.

        Returns
        -------
        bool
            True if both are of the same family with identical parameters.

        Raises
        ------
        ValueError
            If either distribution was constructed with positional args
            (e.g., `poisson(5)` instead of `poisson(mu=5)`).

        Notes
        -----
        - RNG state differences do not affect equality.
        - Only keyword-based initialization for frozen distributions allowed.
        - For `rv_discrete(values=(xk, pk))`, equality requires both `xk` and
        `pk` arrays to match exactly (no numerical tolerance).
        """

        # Case 1: both are frozen scipy distributions
        if isinstance(rv1, rv_frozen) and isinstance(rv2, rv_frozen):
            if len(rv1.args) > 0 or len(rv2.args) > 0:
                raise ValueError(
                    "same_distribution() requires distributions constructed "
                    "with keyword arguments only. For example, poisson(mu=5) "
                    "instead of poisson(5)."
                )
            return rv1.dist.name == rv2.dist.name and rv1.kwds == rv2.kwds

        # Case 2: both are rv_sample (from rv_discrete(values=(xk, pk)))
        if isinstance(rv1, rv_sample) and isinstance(rv2, rv_sample):
            return (
                rv1.name == rv2.name
                and np.array_equal(rv1.xk, rv2.xk)
                and np.array_equal(rv1.pk, rv2.pk)
            )

        return False

    def copy(self) -> "DiscreteRV":
        """
        Creates a deep copy of the random variable, including its RNG state.

        Returns
        -------
        DiscreteRV
            A copy of the random variable.
        """
        copy_rv = DiscreteRV(self.distribution, self.seed)
        copy_rv.rng.bit_generator.state = self.rng.bit_generator.state
        return copy_rv

    def rvs(self, size: int = 1) -> np.ndarray:
        """
        Generates random samples from the distribution.

        Parameters
        ----------
        size : int, optional
            Number of random samples to generate (default is 1).

        Returns
        -------
        np.ndarray
            Array of random samples.  TODO: perhaps return int if size=1?
        """
        return self.distribution.rvs(size=size, random_state=self.rng)

    def mean(self) -> float:
        """
        Returns the mean of the distribution.

        Returns
        -------
        float
            The mean of the distribution.
        """
        return self.distribution.mean()

    def var(self) -> float:
        """
        Returns the variance of the distribution.

        Returns
        -------
        float
            The variance of the distribution.
        """
        return self.distribution.var()

    def ppf(self, p: float) -> int:
        """
        Returns the p-quantile of the distribution (percent-point function).

        Parameters
        ----------
        p : float
            Probability for which the quantile is computed (0 <= p <= 1).

        Returns
        -------
        int
            The minimum integer k such that P(X <= k) >= p. There is one
            exception: ppf(0) returns a - 1, where a is the left endpoint of
            the support.
        """
        return int(self.distribution.ppf(p))

    def reset_rng(self):
        """
        Resets the random number generator (RNG) to the initial seed.
        """
        self.rng = np.random.default_rng(self.seed)


class Poisson(DiscreteRV):
    """
    A seeded Poisson random variable.
    """

    def __init__(self, lam: float, loc: int = 0, seed: int = 0) -> None:
        """
        Initializes the Poisson random variable.

        Parameters
        ----------
        lam : float
            The lambda (rate parameter) of the Poisson distribution.
        loc : int
            The location parameter of the Poisson distribution.
        seed : int, optional
            The seed for the random number generator. Defaults to 0.
        """
        super().__init__(poisson(mu=lam, loc=loc), seed)


class Bernoulli(DiscreteRV):
    """
    A Bernoulli random variable.

    A Bernoulli random variable takes value 1 with probability p
    and value 0 with probability (1-p).
    """

    def __init__(self, p: float, seed: int = 0) -> None:
        """
        Initializes the Bernoulli random variable.

        Parameters
        ----------
        p : float
            Probability of success (value 1). Must be in [0, 1].
        seed : int, optional
            The seed for the random number generator. Defaults to 0.
        """
        super().__init__(bernoulli(p=p), seed)


class CustomRV(DiscreteRV):
    """
    A custom discrete random variable with specified values and probabilities.
    """

    def __init__(
        self, values: list[int], probs: list[float], seed: int = 0
    ) -> None:
        """
        Initializes the custom random variable.

        Parameters
        ----------
        values : list[int]
            Possible values the random variable can take.
        probs : list[float]
            Probabilities for each value (>=0 and must sum to 1).
        seed : int, optional
            Seed for the random number generator.
        """
        dist = rv_discrete(name="custom_rv", values=(values, probs))
        super().__init__(dist, seed)
