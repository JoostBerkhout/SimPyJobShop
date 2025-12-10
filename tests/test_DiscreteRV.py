import numpy as np
import pytest
from scipy.stats import binom, poisson, rv_discrete

from simpyjobshop.DiscreteRV import (
    Bernoulli,
    CustomRV,
    DiscreteRV,
    SeededPoisson,
)


def test_discrete_rv_rvs():
    """
    Test random variate sampling (RVS) from DiscreteRV.
    """
    distribution = poisson(mu=5)
    rv = DiscreteRV(distribution, seed=42)
    samples = rv.rvs(size=5)

    assert isinstance(samples, np.ndarray)
    assert len(samples) == 5


def test_discrete_rv_mean_var():
    """
    Test mean and variance computation of DiscreteRV.
    """
    distribution = poisson(mu=5)
    rv = DiscreteRV(distribution, seed=42)

    assert rv.mean() == pytest.approx(5)
    assert rv.var() == pytest.approx(5)


def test_discrete_rv_ppf():
    """
    Test percent-point function (PPF) of DiscreteRV.
    """
    distribution = poisson(mu=5)
    rv = DiscreteRV(distribution, seed=42)

    quantile = rv.ppf(0.5)
    assert isinstance(quantile, int)
    assert quantile == poisson(mu=5).ppf(0.5)


def test_seeded_poisson_rvs():
    """
    Test random variate sampling (RVS) from SeededPoisson.
    """
    lam = 7
    sp = SeededPoisson(lam=lam, seed=0)

    samples = sp.rvs(size=10)
    assert isinstance(samples, np.ndarray)
    assert len(samples) == 10
    assert np.mean(samples) == pytest.approx(lam, rel=0.1)


def test_seeded_loc_poisson_rvs():
    """
    Test SeededPoisson random variate sampling (RVS) with location (loc).
    """
    lam = 7
    loc = 5
    sp = SeededPoisson(lam=lam, loc=loc, seed=0)

    samples = sp.rvs(size=10)
    assert isinstance(samples, np.ndarray)
    assert len(samples) == 10
    assert np.mean(samples) == pytest.approx(lam + loc, rel=0.1)


def test_seeded_poisson_mean_var():
    """
    Test mean and variance computation of SeededPoisson.
    """
    lam = 7
    sp = SeededPoisson(lam=lam, seed=0)

    assert sp.mean() == pytest.approx(lam)
    assert sp.var() == pytest.approx(lam)


def test_bernoulli_rvs():
    """
    Test random variate sampling (RVS) from Bernoulli.
    """
    p = 0.3
    b = Bernoulli(p=p, seed=42)

    samples = b.rvs(size=10)
    assert isinstance(samples, np.ndarray)
    assert len(samples) == 10

    # Test that sampling is deterministic with the same seed
    b2 = Bernoulli(p=p, seed=42)
    samples2 = b2.rvs(size=10)
    np.testing.assert_array_equal(samples, samples2)


def test_bernoulli_mean_var():
    """
    Test mean and variance computation of Bernoulli.
    """
    p = 0.3
    b = Bernoulli(p=p, seed=42)

    assert b.mean() == pytest.approx(p)
    assert b.var() == pytest.approx(p * (1 - p))


def test_bernoulli_extreme_probabilities():
    """
    Test Bernoulli with extreme probabilities p=0 and p=1.
    """
    # p = 0: always returns 0
    b0 = Bernoulli(p=0.0, seed=42)
    assert b0.mean() == 0.0
    assert b0.var() == 0.0
    samples0 = b0.rvs(size=5)
    np.testing.assert_array_equal(samples0, np.zeros(5))

    # p = 1: always returns 1
    b1 = Bernoulli(p=1.0, seed=42)
    assert b1.mean() == 1.0
    assert b1.var() == 0.0
    samples1 = b1.rvs(size=5)
    np.testing.assert_array_equal(samples1, np.ones(5))


def test_bernoulli_extreme_prob():
    """
    Test Bernoulli with extreme probabilities p=0 and p=1.
    """
    b0 = Bernoulli(p=0.0, seed=0)
    assert b0.mean() == 0.0
    samples0 = b0.rvs(size=5)
    np.testing.assert_array_equal(samples0, np.zeros(5))

    b1 = Bernoulli(p=1.0, seed=0)
    assert b1.mean() == 1.0
    samples1 = b1.rvs(size=5)
    np.testing.assert_array_equal(samples1, np.ones(5))


def test_custom_rv_valid_distribution():
    """
    Test creating a valid CustomRV and sampling from it.
    """
    rv = CustomRV([1, 2, 3], [0.2, 0.3, 0.5])
    sample = rv.rvs(size=10)
    assert all(x in [1, 2, 3] for x in sample)


def test_custom_rv_invalid_length():
    """
    Test creating a CustomRV with invalid length gives a ValueError.
    """
    with pytest.raises(ValueError, match="same shape"):
        CustomRV([1, 2], [0.5])


def test_custom_rv_negative_probability():
    """
    Test creating a CustomRV with negative probability gives a ValueError.
    """
    with pytest.raises(ValueError, match="pk must be non-negative"):
        CustomRV([1, 2], [0.6, -0.4])


def test_custom_rv_probabilities_not_summing_to_one():
    """
    Test creating CustomRV with sum of probabilities not 1 gives a ValueError.
    """
    with pytest.raises(ValueError, match="sum of provided pk is not 1"):
        CustomRV([1, 2, 3], [0.3, 0.3, 0.3])


def test_custom_rv_sampling_is_deterministic_with_seed():
    """
    Test creating a CustomRV with seed is deterministic.
    """
    rv1 = CustomRV([10, 20], [0.5, 0.5], seed=123)
    rv2 = CustomRV([10, 20], [0.5, 0.5], seed=123)

    samples1 = rv1.rvs(size=10)
    samples2 = rv2.rvs(size=10)

    np.testing.assert_array_equal(samples1, samples2)


def test_custom_rv_with_prob_1():
    """
    Test calculations for CustomRV with probability 1 outcome.
    """
    rv = CustomRV([10, 20], [0.0, 1.0], seed=42)

    assert rv.mean() == 20
    assert rv.var() == 0
    assert rv.ppf(0.5) == 20
    assert rv.ppf(0.9) == 20
    samples = rv.rvs(size=10)
    np.testing.assert_array_equal(samples, np.full(10, 20))


def test_custom_rv_with_positive_probs():
    """
    Test calculations for CustomRV with positive probabilities
    """
    rv = CustomRV([10, 20], [0.5, 0.5], seed=42)

    assert rv.mean() == 15
    assert rv.var() == 25
    assert rv.ppf(0.49) == 10
    assert rv.ppf(0.5) == 10
    assert rv.ppf(0.51) == 20


def test_discrete_rv_reset_rng():
    """
    Test resetting RNG of a DiscreteRV.
    """
    distribution = poisson(mu=5)
    rv = DiscreteRV(distribution, seed=42)
    samples = rv.rvs(size=5)
    rv.reset_rng()
    samples_after_reset = rv.rvs(size=5)
    np.testing.assert_array_equal(samples, samples_after_reset)


@pytest.fixture(params=["poisson", "custom"])
def rv_factory(request):
    """Factory fixture for creating DiscreteRV or CustomRV.

    Parameters
    ----------
    request.param : {"poisson", "custom"}
        Distribution type to build.

    Returns
    -------
    function
        A factory function that accepts a `seed` and returns the
        corresponding random variable.
    """
    kind = request.param

    def _factory(seed=42):
        if kind == "poisson":
            return DiscreteRV(poisson(mu=5), seed=seed)
        elif kind == "custom":
            return CustomRV([0, 10], [0.5, 0.5], seed=seed)
        else:
            raise ValueError(f"Unknown kind: {kind}")

    return _factory


def test_equality(rv_factory):
    """
    Test equality between the same DiscreteRVs.
    """
    rv1 = rv_factory(seed=42)
    rv2 = rv_factory(seed=42)
    assert rv1 == rv2


def test_seed_inequality(rv_factory):
    """
    Test inequality between DiscreteRV with different seeds.
    """
    rv1 = rv_factory(seed=42)
    rv2 = rv_factory(seed=43)
    assert rv1 != rv2


def test_rng_state_inequality(rv_factory):
    """
    Test inequality between DiscreteRV with different RNG states.
    """
    rv1 = rv_factory(seed=42)
    rv2 = rv_factory(seed=42)

    rv1.rvs(size=1)
    assert rv1 != rv2

    rv2.rvs(size=1)
    assert rv1 == rv2

    rv1.reset_rng()
    assert rv1 != rv2

    rv2.reset_rng()
    assert rv1 == rv2


def test_same_distribution_poisson_equal():
    """
    Test same_distribution in case of equality.
    """
    rv1 = poisson(mu=5, loc=1)
    rv2 = poisson(mu=5, loc=1)
    assert DiscreteRV.same_distribution(rv1, rv2)

    # RNG state can be different
    rv1.rvs()
    assert DiscreteRV.same_distribution(rv1, rv2)


def test_same_distribution_raises_on_positional_args():
    """
    same_distribution should raise ValueError if either distribution
    was constructed using positional arguments instead of keywords.
    """
    rv1 = poisson(5)
    rv2 = poisson(mu=5)

    with pytest.raises(ValueError, match="keyword arguments only"):
        DiscreteRV.same_distribution(rv1, rv2)

    # And vice versa
    with pytest.raises(ValueError, match="keyword arguments only"):
        DiscreteRV.same_distribution(rv2, rv1)

    # Also test when both have positional args
    rv1 = binom(10, 0.5)
    rv2 = binom(10, 0.5)
    with pytest.raises(ValueError):
        DiscreteRV.same_distribution(rv1, rv2)


def test_same_distribution_poisson_different_param():
    """
    Test same_distribution in case of different parameter.
    """
    rv1 = poisson(mu=5)
    rv2 = poisson(mu=6)
    assert not DiscreteRV.same_distribution(rv1, rv2)

    # Now same mean but different locations
    rv1 = poisson(mu=5, loc=1)
    rv2 = poisson(mu=5, loc=2)
    assert not DiscreteRV.same_distribution(rv1, rv2)


def test_same_distribution_different_distributions():
    """
    Test same_distribution for different distributions types.
    """
    # Two different rv_frozen distributions
    rv1 = poisson(mu=5)
    rv2 = binom(n=10, p=0.5)
    assert not DiscreteRV.same_distribution(rv1, rv2)

    # Two different rv_sample distributions
    rv1 = rv_discrete(values=([0, 10], [0.5, 0.5]))
    rv2 = rv_discrete(values=([4, 6], [0.5, 0.5]))
    assert not DiscreteRV.same_distribution(rv1, rv2)

    # rv_frozen and rv_sample distributions, resp.
    rv1 = poisson(mu=5)  # rv_frozen
    rv2 = rv_discrete(values=([0, 10], [0.5, 0.5]))  # rv_sample (same mean)
    assert not DiscreteRV.same_distribution(rv1, rv2)


def test_same_distribution_same_custom_rv():
    """
    Test same_distribution for equal custom rv_discrete's.
    """
    xk = [0, 3]
    pk = [0.5, 0.5]
    rv1 = rv_discrete(values=(xk, pk))
    rv2 = rv_discrete(values=(xk, pk))
    assert DiscreteRV.same_distribution(rv1, rv2)


def test_same_distribution_custom_rv_different_support():
    """
    Test same_distribution for rv_discrete's with different support.
    """
    rv1 = rv_discrete(values=([0, 3], [0.5, 0.5]))
    rv2 = rv_discrete(values=([0, 4], [0.5, 0.5]))
    assert not DiscreteRV.same_distribution(rv1, rv2)


def test_same_distribution_custom_rv_different_probabilities():
    """
    Test same_distribution for rv_discrete's with different probabilities.
    """
    rv1 = rv_discrete(values=([0, 3], [0.5, 0.5]))
    rv2 = rv_discrete(values=([0, 3], [0.6, 0.4]))
    assert not DiscreteRV.same_distribution(rv1, rv2)


def test_discrete_rv_copy(rv_factory):
    """
    Test that copying a DiscreteRV creates a deep copy.
    """
    rv = rv_factory(seed=42)

    rv_copy = rv.copy()
    assert rv == rv_copy

    # Advance rv's RNG and check they are different
    rv.rvs(size=5)
    assert rv != rv_copy

    # A new copy of rv should be equal again
    new_rv_copy = rv.copy()
    assert rv == new_rv_copy

    # Resetting RNG of rv should ensure it is equal to rv_copy
    rv.reset_rng()
    assert rv == rv_copy
    assert rv != new_rv_copy
