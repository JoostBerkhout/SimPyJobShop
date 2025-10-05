import pytest
from numpy.testing import assert_equal

from simpyjobshop.DiscreteRV import CustomRV, SeededPoisson
from simpyjobshop.RandomModel import RandomModel


def test_add_job_attributes():
    """
    Tests that adding a job to the rand_model correctly sets the attributes.
    """
    rand_model = RandomModel()

    job_attrs = ["weight", "release_date", "due_date", "deadline"]
    dists = {k: SeededPoisson(mean) for mean, k in enumerate(job_attrs)}
    rand_job = rand_model.add_job(**dists, name="job")
    job = rand_job.entity

    # Check that the job attributes are initialized to their mean values
    assert_equal(job.weight, 0)
    assert_equal(job.release_date, 1)
    assert_equal(job.due_date, 2)
    assert_equal(job.deadline, 3)
    assert_equal(job.name, "job")

    # Check that the distributions are correctly stored in the RandomJob
    assert rand_job.distributions == dists


@pytest.fixture
def base_model():
    rand_model = RandomModel()

    rv_due_date = CustomRV([0, 3], [0.5, 0.5])
    rand_job = rand_model.add_job(due_date=rv_due_date)
    job = rand_job.entity  # with due date set to 1
    machine = rand_model.add_machine()
    tasks = [rand_model.add_task(job=job) for _ in range(2)]

    for task, duration in zip(tasks, [1, 2], strict=True):
        rand_model.add_mode(task, machine, duration)

    rand_model.set_objective(weight_total_tardiness=1)
    yield rand_model
    rand_model.reset_rngs()  # reset RNGs after test


def test_solve(base_model):
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"


def test_solve_percentile_1(base_model):
    base_model.set_percentile_data(1)
    result = base_model.solve(display=False)
    assert result.objective == 0
    assert result.status.value == "Optimal"


def test_solve_percentile_low(base_model):
    base_model.set_percentile_data(0)
    result = base_model.solve(display=False)
    assert result.objective == 0
    assert result.status.value == "Optimal"

    base_model.set_percentile_data(0.01)
    result = base_model.solve(display=False)
    assert result.objective == 3
    assert result.status.value == "Optimal"


def test_solve_mean(base_model):
    base_model.set_mean_data()
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"


def test_solve_random(base_model):
    rv = CustomRV([0, 3], [0.5, 0.5])
    due_dates = rv.rvs(5)
    for due_date in due_dates:
        base_model.set_random_data()
        result = base_model.solve(display=False)
        expected_objective = 3 - due_date
        assert result.objective == expected_objective
        assert result.status.value == "Optimal"


def test_reset_rngs(base_model):
    rv = CustomRV([0, 3], [0.5, 0.5])
    rand_job = list(base_model.job_to_rand_job.values())[0]
    dist = rand_job.distributions["due_date"]
    assert rv == dist

    base_model.set_random_data()
    assert rv != dist

    base_model.reset_rngs()
    assert rv == dist


def test_mean_and_percentile_consecutive(base_model):
    base_model.set_mean_data()
    result = base_model.solve(display=False)
    assert result.objective == 2
    assert result.status.value == "Optimal"

    base_model.set_percentile_data(1)
    result = base_model.solve(display=False)
    assert result.objective == 0
    assert result.status.value == "Optimal"
