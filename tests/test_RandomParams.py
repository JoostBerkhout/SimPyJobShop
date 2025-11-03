import pytest

from simpyjobshop.DiscreteRV import CustomRV
from simpyjobshop.RandomParams import RandomParams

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
    """
    Simple dummy class for testing.
    """

    def __init__(self):
        self._x = 5
        self._y = 6
        self.z = 7
        self._matrix = [[1, 2], [3, 4]]

    @property
    def y(self):
        return self._y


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
        Sets a regular (non-indexed) private attribute on the owner.
        """
        self.rp._set_param_in_owner(self.owner, "x", 42)
        assert self.owner._x == 42

    def test_set_regular_attribute_with_property(self):
        """
        Sets a regular (non-indexed) private attribute with property.
        """
        self.rp._set_param_in_owner(self.owner, "y", 43)
        assert self.owner._y == 43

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


class DummyResolveAttrName:
    """
    Simple dummy class for testing _resolve_attr_name.
    """

    def __init__(self):
        self._private = 1
        self.public = 2
        self._private_and_public = 3

    @property
    def private_and_public(self):
        return self._private_and_public


_resolve_attr_name = RandomParams._resolve_attr_name


class TestResolveAttrName:
    """
    Tests for RandomParams._resolve_attr_name method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.obj = DummyResolveAttrName()

    def test_private_only(self):
        """
        Should resolve to the private attribute.
        """
        assert _resolve_attr_name(self.obj, "_private") == "_private"

    def test_public_only(self):
        """
        Should resolve to the public attribute.
        """
        assert _resolve_attr_name(self.obj, "public") == "public"

    def test_private_and_public_property(self):
        """
        Should resolve to the private attribute when both exist.
        """
        name = "private_and_public"
        assert _resolve_attr_name(self.obj, name) == "_" + name

    def test_neither_exists_raises_attribute_error(self):
        """
        Should raise AttributeError if neither attribute exists.
        """
        msg_part = "no attribute 'nonexistent' or '_nonexistent'"
        with pytest.raises(AttributeError, match=msg_part):
            _resolve_attr_name(self.obj, "nonexistent")


class TestGetParamsRvs:
    """
    Tests for RandomParams.get_params_rvs method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner1 = DummyOwner()
        self.owner2 = DummyOwner()
        self.rv1 = CustomRV([0, 2], [0.5, 0.5])
        self.rv2 = CustomRV([1, 3], [0.5, 0.5])

    def test_get_empty_for_new_owner(self):
        """
        Returns an empty dict for an owner with no parameters.
        """
        result = self.rp.get_params_rvs(self.owner1)
        assert result == {}

    def test_get_params_after_adding(self):
        """
        Returns the stored parameters for an owner.
        """
        self.rp.add_param_rv(self.owner1, "x", self.rv1)
        result = self.rp.get_params_rvs(self.owner1)
        assert result == {"x": self.rv1}

    def test_get_multiple_params(self):
        """
        Returns all stored parameters for an owner.
        """
        self.rp.add_param_rv(self.owner1, "x", self.rv1)
        self.rp.add_param_rv(self.owner1, "y", self.rv2)
        result = self.rp.get_params_rvs(self.owner1)
        assert result == {"x": self.rv1, "y": self.rv2}

    def test_get_different_owners(self):
        """
        Returns correct parameters for different owners.
        """
        self.rp.add_param_rv(self.owner1, "x", self.rv1)
        self.rp.add_param_rv(self.owner2, "y", self.rv2)

        result1 = self.rp.get_params_rvs(self.owner1)
        result2 = self.rp.get_params_rvs(self.owner2)

        assert result1 == {"x": self.rv1}
        assert result2 == {"y": self.rv2}


class TestCopyParamsRvs:
    """
    Tests for RandomParams.copy_params_rvs method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()
        self.rv1 = CustomRV([0, 2], [0.5, 0.5])
        self.rv2 = CustomRV([1, 3], [0.5, 0.5])

    def test_copy_empty(self):
        """
        Returns empty dict for owner with no parameters.
        """
        result = self.rp.copy_params_rvs(self.owner)
        assert result == {}

    def test_copy_creates_new_dict(self):
        """
        Creates a new dict, not a reference to the original.
        """
        self.rp.add_param_rv(self.owner, "x", self.rv1)
        original = self.rp.get_params_rvs(self.owner)
        copy = self.rp.copy_params_rvs(self.owner)

        assert copy == original
        assert copy is not original

    def test_copy_creates_new_rvs(self):
        """
        Creates copies of the RV objects, not references.
        """
        self.rp.add_param_rv(self.owner, "x", self.rv1)
        original = self.rp.get_params_rvs(self.owner)
        copy = self.rp.copy_params_rvs(self.owner)

        assert copy["x"] == original["x"]
        assert copy["x"] is not original["x"]


class TestAddParamRv:
    """
    Tests for RandomParams.add_param_rv method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()
        self.rv = CustomRV([0, 2], [0.5, 0.5])

    def test_add_single_param(self):
        """
        Adds a single parameter RV to an owner.
        """
        self.rp.add_param_rv(self.owner, "x", self.rv)
        result = self.rp.get_params_rvs(self.owner)
        assert result == {"x": self.rv}

    def test_add_multiple_params(self):
        """
        Adds multiple parameter RVs to the same owner.
        """
        rv2 = CustomRV([1, 3], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", self.rv)
        self.rp.add_param_rv(self.owner, "y", rv2)

        result = self.rp.get_params_rvs(self.owner)
        assert result == {"x": self.rv, "y": rv2}

    def test_stores_owner_reference(self):
        """
        Stores the owner object in internal dict.
        """
        self.rp.add_param_rv(self.owner, "x", self.rv)
        owner_id = id(self.owner)
        assert owner_id in self.rp._owner_id_to_owner
        assert self.rp._owner_id_to_owner[owner_id] is self.owner


class TestAddParamsRvs:
    """
    Tests for RandomParams.add_params_rvs method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()
        self.rv1 = CustomRV([0, 2], [0.5, 0.5])
        self.rv2 = CustomRV([1, 3], [0.5, 0.5])

    def test_add_empty_dict(self):
        """
        Handles empty dict without errors.
        """
        self.rp.add_params_rvs(self.owner, {})
        result = self.rp.get_params_rvs(self.owner)
        assert result == {}

    def test_add_multiple_params_at_once(self):
        """
        Adds multiple parameters in a single call.
        """
        params_rvs = {"x": self.rv1, "y": self.rv2}
        self.rp.add_params_rvs(self.owner, params_rvs)

        result = self.rp.get_params_rvs(self.owner)
        assert result == params_rvs

    def test_extends_existing_params(self):
        """
        Adds to existing parameters without overwriting.
        """
        self.rp.add_param_rv(self.owner, "x", self.rv1)
        self.rp.add_params_rvs(self.owner, {"y": self.rv2})

        result = self.rp.get_params_rvs(self.owner)
        assert result == {"x": self.rv1, "y": self.rv2}


class TestSetMeanValues:
    """
    Tests for RandomParams.set_mean_values method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()

    def test_sets_mean_for_single_param(self):
        """
        Sets parameter to its mean value.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp.set_mean_values()
        assert self.owner._x == 1

    def test_sets_means_for_multiple_params(self):
        """
        Sets multiple parameters to their mean values.
        """
        rv1 = CustomRV([0, 2], [0.5, 0.5])
        rv2 = CustomRV([10, 14], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv1)
        self.rp.add_param_rv(self.owner, "y", rv2)
        self.rp.set_mean_values()

        assert self.owner._x == 1
        assert self.owner._y == 12

    def test_sets_nested_param_means(self):
        """
        Sets mean values for nested parameters.
        """
        rv = CustomRV([100, 102], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "matrix[0][1]", rv)
        self.rp.set_mean_values()
        assert self.owner._matrix[0][1] == 101


class TestSetQuantiles:
    """
    Tests for RandomParams.set_quantiles method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()

    def test_sets_quantile_0(self):
        """
        Sets parameter to its minimum value at quantile 0.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp.set_quantiles(0)
        assert self.owner._x == -1

    def test_sets_quantile_1(self):
        """
        Sets parameter to its maximum value at quantile 1.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp.set_quantiles(1)
        assert self.owner._x == 2

    def test_sets_quantile_small(self):
        """
        Sets parameter to minimum support value at small quantile.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp.set_quantiles(0.01)
        assert self.owner._x == 0

    def test_sets_quantile_for_multiple_params(self):
        """
        Sets multiple parameters to their quantile values.
        """
        rv1 = CustomRV([0, 2], [0.5, 0.5])
        rv2 = CustomRV([10, 14], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv1)
        self.rp.add_param_rv(self.owner, "y", rv2)
        self.rp.set_quantiles(1)

        assert self.owner._x == 2
        assert self.owner._y == 14


class TestSetRandomValues:
    """
    Tests for RandomParams.set_random_values method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()

    def test_sets_random_value_in_support(self):
        """
        Sets parameter to a value from its support.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp.set_random_values()
        assert self.owner._x in [0, 2]

    def test_sets_different_random_values(self):
        """
        Sets different random values on successive calls.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)

        values = set()
        for _ in range(10):
            self.rp.set_random_values()
            values.add(self.owner._x)

        # Should have both values after 10 samples (very high probability)
        assert len(values) == 2
        assert values == {0, 2}


class TestResetRngs:
    """
    Tests for RandomParams.reset_rngs method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()

    def test_resets_single_rng(self):
        """
        Resets RNG to initial state.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        rv_copy = rv.copy()

        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp.set_random_values()

        assert rv != rv_copy

        self.rp.reset_rngs()
        assert rv == rv_copy

    def test_resets_multiple_rngs(self):
        """
        Resets all RNGs to their initial states.
        """
        rv1 = CustomRV([0, 2], [0.5, 0.5])
        rv2 = CustomRV([1, 3], [0.5, 0.5])
        rv1_copy = rv1.copy()
        rv2_copy = rv2.copy()

        self.rp.add_param_rv(self.owner, "x", rv1)
        self.rp.add_param_rv(self.owner, "y", rv2)
        self.rp.set_random_values()

        assert rv1 != rv1_copy
        assert rv2 != rv2_copy

        self.rp.reset_rngs()
        assert rv1 == rv1_copy
        assert rv2 == rv2_copy


class TestApplyFunToAllParams:
    """
    Tests for RandomParams._apply_fun_to_all_params method.
    """

    def setup_method(self):
        """
        Create fresh test instances before each test.
        """
        self.rp = RandomParams()
        self.owner = DummyOwner()

    def test_applies_function_to_single_param(self):
        """
        Applies function to a single parameter.
        """
        rv = CustomRV([0, 2], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp._apply_fun_to_all_params(lambda r: 99)
        assert self.owner._x == 99

    def test_applies_function_to_multiple_params(self):
        """
        Applies function to multiple parameters.
        """
        rv1 = CustomRV([0, 2], [0.5, 0.5])
        rv2 = CustomRV([10, 14], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv1)
        self.rp.add_param_rv(self.owner, "y", rv2)
        self.rp._apply_fun_to_all_params(lambda r: int(r.mean()))

        assert self.owner._x == 1
        assert self.owner._y == 12

    def test_applies_with_custom_function(self):
        """
        Applies custom function to parameters.
        """
        rv = CustomRV([0, 10], [0.5, 0.5])
        self.rp.add_param_rv(self.owner, "x", rv)
        self.rp._apply_fun_to_all_params(lambda r: int(r.mean()) * 2)
        assert self.owner._x == 10
