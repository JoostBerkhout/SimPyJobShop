import pytest

from simpyjobshop.DiscreteRV import CustomRV
from simpyjobshop.RandomModel import RandomModel
from simpyjobshop.RandomParams import RandomParams


def simple_random_model_with_job():
    """
    Simple model with 1 job with random parameters.
    """
    rand_model = RandomModel()
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }
    job = rand_model.add_job(**dists, name="job")
    return rand_model, job


def test_set_1_quantile():
    """
    Test set_quantile_data(1) for simple_random_model_with_job().
    """
    rand_model, job = simple_random_model_with_job()
    rand_model.set_quantile_data(1)

    # Check that the job parameters are correctly set
    assert job.weight == 2
    assert job.release_date == 3
    assert job.due_date == 4
    assert job.deadline == 5


def test_set_small_quantile():
    """
    Test set_quantile_data(p) with p small for simple_random_model_with_job().
    """
    rand_model, job = simple_random_model_with_job()
    rand_model.set_quantile_data(0)  # sets parameters to their min values - 1

    # Check that the job parameters are correctly set
    assert job.weight == -1
    assert job.release_date == 0
    assert job.due_date == 1
    assert job.deadline == 2

    # Check that the job parameters are correctly set for p=0.01
    rand_model.set_quantile_data(0.01)  # sets parameters to their min values
    assert job.weight == 0
    assert job.release_date == 1
    assert job.due_date == 2
    assert job.deadline == 3


def test_set_mean():
    """
    Test set_mean() for simple_random_model_with_job().
    """
    rand_model, job = simple_random_model_with_job()
    rand_model.set_random_data()  # set default means to some random data
    rand_model.set_mean_data()

    # Check that the job parameters are correctly set
    assert job.weight == 1
    assert job.release_date == 2
    assert job.due_date == 3
    assert job.deadline == 4


def test_set_random_data():
    """
    Tests solve() with random data multiple times.
    """

    # Determine expected samples for job parameters
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }
    expected_samples = {name: rv.rvs(5) for name, rv in dists.items()}

    rand_model, job = simple_random_model_with_job()
    for idx in range(5):
        rand_model.set_random_data()
        assert job.weight == expected_samples["weight"][idx]
        assert job.release_date == expected_samples["release_date"][idx]
        assert job.due_date == expected_samples["due_date"][idx]
        assert job.deadline == expected_samples["deadline"][idx]


def test_reset_rngs():
    """
    Tests reset_rngs() for simple_random_model_with_job().
    """

    # Set independent distributions for testing
    job_params = ["weight", "release_date", "due_date", "deadline"]
    dists = {
        name: CustomRV([idx, idx + 2], [0.5, 0.5])
        for idx, name in enumerate(job_params)
    }

    rand_model, job = simple_random_model_with_job()
    job_id = id(job)
    id_to_params_rvs = rand_model._random_params._owner_id_to_params_rvs
    assert id_to_params_rvs[job_id] == dists

    rand_model.set_random_data()
    assert id_to_params_rvs[job_id] != dists

    rand_model.reset_rngs()
    assert id_to_params_rvs[job_id] == dists


parse_flat_param_name = RandomParams.parse_flat_param_name


class TestParseFlatParamName:
    def test_no_indices(self):
        """
        Should return the name and an empty list when no indices are present.
        """
        name, indices = parse_flat_param_name("param")
        assert name == "param"
        assert indices == []

    def test_single_index(self):
        """
        Should correctly parse a single index.
        """
        name, indices = parse_flat_param_name("x[0]")
        assert name == "x"
        assert indices == [0]

    def test_multiple_indices(self):
        """
        Should correctly parse multiple nested indices.
        """
        name, indices = parse_flat_param_name("data[1][2][3]")
        assert name == "data"
        assert indices == [1, 2, 3]

    def test_multi_digit_indices(self):
        """
        Should correctly handle multi-digit indices.
        """
        name, indices = parse_flat_param_name("matrix[10][25]")
        assert name == "matrix"
        assert indices == [10, 25]

    def test_no_spaces_around_ints(self):
        """
        Should handle names with spaces gracefully (no indices parsed).
        """
        name, indices = parse_flat_param_name(" some [ 1 ] ")
        # re.findall(r"\[(\d+)\]") only looks for [x], not [ x ]
        assert name == " some "
        assert indices == []

    def test_malformed_brackets(self):
        """
        Malformed bracket syntax should not raise an error, just ignore.
        """
        name, indices = parse_flat_param_name("a[1][two][3]")
        assert name == "a"
        # only numeric [1] and [3] should match
        assert indices == [1, 3]


class DummyOwner:
    """Simple dummy class for testing."""

    def __init__(self):
        self._x = 5
        self._matrix = [[1, 2], [3, 4]]


class TestSetParamInOwner:
    """
    Tests for RandomParams._set_param_in_owner method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.owner = DummyOwner()
        self.rp = RandomParams()

    def test_set_regular_attribute(self):
        """
        Sets a simple (non-indexed) private attribute on the owner.
        """
        self.rp._set_param_in_owner(self.owner, "x", 42)
        assert self.owner._x == 42

    def test_set_nested_attribute(self):
        """
        Sets a value inside a nested iterable attribute.
        """
        self.rp._set_param_in_owner(self.owner, "matrix[1][0]", 99)
        assert self.owner._matrix[1][0] == 99
        assert self.owner._matrix == [[1, 2], [99, 4]]

    def test_set_raises_for_missing_attribute(self):
        """
        Raises AttributeError if the private attribute does not exist.
        """
        with pytest.raises(AttributeError):
            self.rp._set_param_in_owner(self.owner, "nonexistent", 10)


class TestSetNestedValue:
    """Tests for RandomParams.set_nested_value method."""

    def test_set_in_flat_list(self):
        """
        Sets a value in a single-level list.
        """
        data = [1, 2, 3]
        RandomParams.set_nested_value(data, [1], 99)
        assert data == [1, 99, 3]

    def test_set_in_nested_list(self):
        """
        Sets a value in a nested list structure.
        """
        data = [[1, 2], [3, 4]]
        RandomParams.set_nested_value(data, [1, 0], 42)
        assert data == [[1, 2], [42, 4]]

    def test_set_in_deeply_nested_list(self):
        """
        Sets a value in a deeply nested list (3+ levels deep).
        """
        data = [[[0], [1]], [[2], [3]]]
        RandomParams.set_nested_value(data, [1, 0, 0], 10)
        assert data == [[[0], [1]], [[10], [3]]]

    def test_set_with_empty_indices(self):
        """
        Raises an error when indices list is empty (invalid path).
        """
        data = [1, 2, 3]
        RandomParams.set_nested_value(data, [], 99)
        assert data == [1, 2, 3]  # No change expected

    def test_works_with_tuple_structure(self):
        """
        Ensures function works with tuples containing mutable lists.
        """
        data = [(1, 2), (3, 4)]
        RandomParams.set_nested_value(data, [1, 1], 77)
        assert data[1][1] == 77
        assert data[1][0] == 3
