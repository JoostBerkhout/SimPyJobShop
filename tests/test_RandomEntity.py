import pytest
from scipy.stats import poisson

from pyjobshop import Job, SetupTime, Task
from simpyjobshop import SeededPoisson
from simpyjobshop.RandomEntity import RandomEntity


@pytest.fixture
def entities():
    """
    Return a list of initialized Job, Task, and SetupTime objects.
    """
    job = Job()
    job._attr1 = 1
    job._attr2 = 2
    job._attr3 = 3

    task = Task()
    task._attr1 = 1
    task._attr2 = 2
    task._attr3 = 3

    setup_time = SetupTime(0, 0, 0, 0)
    setup_time._attr1 = 1
    setup_time._attr2 = 2
    setup_time._attr3 = 3

    return [job, task, setup_time]


ENTITY_INDICES = [0, 1, 2]  # Indices for Job, Task, SetupTime


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_enough_entity_indices(index, entities):
    """
    Test that ENTITY_INDICES is correctly set.
    """

    num_entities = len(entities)
    expected_entity_idxs = list(range(num_entities))
    msg = f"Correct ENTITY_INDICES above manually to {expected_entity_idxs}!"
    assert ENTITY_INDICES == expected_entity_idxs, msg


@pytest.fixture
def distributions():
    """
    Return a base set of seeded Poisson distributions.
    """
    return {
        "attr1": SeededPoisson(lam=5, seed=42),
        "attr2": SeededPoisson(lam=10, seed=42),
    }


@pytest.fixture
def constants():
    """
    Return a base set of constants.
    """
    return {"attr3": 3}


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_random_entity_eq(index, entities, distributions, constants):
    """
    Test __eq__ method for RandomEntity.
    """
    entity = entities[index]
    rand_entity_1 = RandomEntity(entity, distributions, constants)
    rand_entity_2 = RandomEntity(entity, distributions, constants)

    # Equal objects
    assert rand_entity_1 == rand_entity_2

    # Different distributions
    diff_dists = {
        "attr1": SeededPoisson(lam=6, seed=42),
        "attr2": SeededPoisson(lam=10, seed=42),
    }
    rand_entity_diff = RandomEntity(entity, diff_dists, constants)
    assert rand_entity_1 != rand_entity_diff

    # Different constants
    diff_consts = {"attr3": 4}
    rand_entity_diff = RandomEntity(entity, distributions, diff_consts)
    assert rand_entity_1 != rand_entity_diff

    if not isinstance(entity, Job):
        # Different entity type
        other_entity = Job()
        other_entity._attr1 = other_entity._attr2 = other_entity._attr3 = 1
        rand_entity_diff = RandomEntity(other_entity, distributions, constants)
        assert rand_entity_1 != rand_entity_diff

    # Type safety
    with pytest.raises(TypeError):
        assert rand_entity_1 == "not a RandomEntity"


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_set_mean_values(index, entities, distributions, constants):
    """
    Test that set_mean_values assigns mean values to attributes.
    """
    entity = entities[index]
    rand_entity = RandomEntity(entity, distributions, constants)
    rand_entity.set_mean_values()

    assert entity._attr1 == 5  # type: ignore
    assert entity._attr2 == 10  # type: ignore
    assert entity._attr3 == 3  # type: ignore


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_set_quantiles(index, entities, distributions, constants):
    """
    Test that set_quantiles assigns correct quantile values.
    """
    entity = entities[index]
    rand_entity = RandomEntity(entity, distributions, constants)

    for q in [0.1, 0.9]:
        rand_entity.set_quantiles(q)
        assert entity._attr1 == poisson(5).ppf(q)  # type: ignore
        assert entity._attr2 == poisson(10).ppf(q)  # type: ignore
        assert entity._attr3 == 3  # type: ignore


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_set_random_values(index, entities, distributions, constants):
    """
    Test that set_random_values produces reproducible random draws.
    """
    entity = entities[index]
    rand_entity = RandomEntity(entity, distributions, constants)

    copy_dist1 = distributions["attr1"].copy()
    copy_dist2 = distributions["attr2"].copy()
    samples1 = copy_dist1.rvs(size=5)
    samples2 = copy_dist2.rvs(size=5)

    for i in range(5):
        rand_entity.set_random_values()
        assert entity._attr1 == samples1[i]  # type: ignore
        assert entity._attr2 == samples2[i]  # type: ignore
        assert entity._attr3 == 3  # type: ignore


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_reset_rngs(index, entities, distributions, constants):
    """
    Test that reset_rngs resets random number generators' (RNGs) state.
    """
    entity = entities[index]
    rand_entity = RandomEntity(entity, distributions, constants)

    # The following advances the RNGs' states
    samples1 = distributions["attr1"].rvs(size=5)
    samples2 = distributions["attr2"].rvs(size=5)

    # So calling set_random_values now should yield different results
    for i in range(5):
        rand_entity.set_random_values()
        assert entity._attr1 != samples1[i]  # type: ignore
        assert entity._attr2 != samples2[i]  # type: ignore
        assert entity._attr3 == 3  # type: ignore

    # Reset RNGs and check if we get the original samples again
    rand_entity.reset_rngs()
    for i in range(5):
        rand_entity.set_random_values()
        assert entity._attr1 == samples1[i]  # type: ignore
        assert entity._attr2 == samples2[i]  # type: ignore
        assert entity._attr3 == 3  # type: ignore


@pytest.mark.parametrize("index", ENTITY_INDICES)
def test_consecutive_calls(index, entities, distributions, constants):
    """
    Test some consecutive 'set' calls.
    """
    entity = entities[index]
    rand_entity = RandomEntity(entity, distributions, constants)
    rand_entity.set_random_values()  # To change values from initial ones

    # Now set mean values
    rand_entity.set_mean_values()
    assert entity._attr1 == 5  # type: ignore
    assert entity._attr2 == 10  # type: ignore
    assert entity._attr3 == 3  # type: ignore

    # Now set 0.5-quantile values
    rand_entity.set_quantiles(0.5)
    assert entity._attr1 == poisson(5).ppf(0.5)  # type: ignore
    assert entity._attr2 == poisson(10).ppf(0.5)  # type: ignore
    assert entity._attr3 == 3  # type: ignore

    # Now set mean values again
    rand_entity.set_mean_values()
    assert entity._attr1 == 5  # type: ignore
    assert entity._attr2 == 10  # type: ignore
    assert entity._attr3 == 3  # type: ignore
