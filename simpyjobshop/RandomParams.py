import re
from collections import defaultdict
from typing import Callable, Sequence

from simpyjobshop.DiscreteRV import DiscreteRV


class RandomParams:
    """
    Stores PyJobShop's random parameters (DiscreteRVs) and their connection
    to PyJobShop objects (their "owners" named throughout).
    """

    def __init__(self):
        self._owner_id_to_params_rvs: dict[int, dict[str, DiscreteRV]] = (
            defaultdict(dict)
        )
        self._owner_id_to_owner: dict[int, object] = {}

    def get_params_rvs(self, owner: object) -> dict[str, DiscreteRV]:
        """
        Get the parameters' random variables for the given owner.

        If owner is not found, an empty dict is returned.
        """
        owner_id = id(owner)
        return self._owner_id_to_params_rvs.get(owner_id, {})

    def copy_params_rvs(self, owner: object) -> dict[str, DiscreteRV]:
        """
        Returns a copy of the parameter's random variables for the given owner.

        If owner is not found, an empty dict is returned.
        """
        params_rvs = self.get_params_rvs(owner)
        new_params_rvs = {k: v.copy() for k, v in params_rvs.items()}
        return new_params_rvs

    def add_param_rv(self, owner: object, name: str, rv: DiscreteRV):
        """
        Adds a parameter random variable along with its owner object.
        """
        owner_id = id(owner)
        self._owner_id_to_owner[owner_id] = owner
        self._owner_id_to_params_rvs[owner_id][name] = rv

    def add_params_rvs(self, owner: object, params_rvs: dict[str, DiscreteRV]):
        """
        Adds parameters' random variables along with their owner object.
        """
        for name, rv in params_rvs.items():
            self.add_param_rv(owner, name, rv)

    @staticmethod
    def parse_flat_param_name(name: str) -> tuple[str, list[int]]:
        """
        Parse a flattened parameter name into its base name and index list.

        Splits a string like 'param[1][2][3]' into ('param', [1, 2, 3]).

        Parameters
        ----------
        name : str
            Flattened parameter name containing optional bracketed indices.

        Returns
        -------
        tuple[str, list[int]]
            Base attribute name and list of integer indices extracted from it.
        """
        attr_name = name.split("[")[0]
        indices = [int(i) for i in re.findall(r"\[(\d+)\]", name)]
        return attr_name, indices

    @staticmethod
    def set_nested_value(target: Sequence, indices: list[int], value: int):
        """
        Set a value at a specific nested index path within the target.

        Recursively traverses `target` along `indices` and sets `value`. Lists
        are modified in-place, tuples are replaced with a new tuple containing
        the updated element.

        TODO: Perhaps make more specific -> target: list | list[tuple]
            Since it is only used for demand and breaks which consists
            of list | list[tuple]. This may simplify the code and type hints.

        Parameters
        ----------
        target
            A nested structure (e.g., list of lists).
        indices
            The sequence of indices to traverse in target, respectively.
        value
            The value to set.
        """
        if not indices:
            return value

        idx = indices[0]

        # Recurse
        sub_target = target[idx]
        new_sub = RandomParams.set_nested_value(sub_target, indices[1:], value)

        if isinstance(target, tuple):
            return tuple(
                new_sub if i == idx else x for i, x in enumerate(target)
            )  # Create new tuple with updated value
        elif isinstance(target, list):
            target[idx] = new_sub
            return target
        else:
            raise TypeError("Target must be a list or tuple.")

    def set_mean_values(self):
        """
        Assigns int-casted mean values to all random parameters.
        """
        self._apply_fun_to_all_params(lambda rv: int(rv.mean()))

    def set_quantiles(self, p: float):
        """
        Assigns int-casted p-quantile values to all random parameters.
        """
        self._apply_fun_to_all_params(lambda rv: int(rv.ppf(p)))

    def set_random_values(self):
        """
        Assigns int-casted random values to all random parameters.
        """
        self._apply_fun_to_all_params(lambda rv: int(rv.rvs()[0]))

    def reset_rngs(self):
        """
        Resets the random number generators of all stored random parameters.
        """
        for params in self._owner_id_to_params_rvs.values():
            for rv in params.values():
                rv.reset_rng()

    def set_param_to_mean(self, owner: object, name: str):
        """
        Assigns int-casted mean value to a specific random parameter.
        """
        self._apply_fun_to_param(owner, name, lambda rv: int(rv.mean()))

    def set_param_to_quantile(self, owner: object, name: str, p: float):
        """
        Assigns int-casted p-quantile value to a specific random parameter.
        """
        self._apply_fun_to_param(owner, name, lambda rv: int(rv.ppf(p)))

    def set_param_to_random(self, owner: object, name: str):
        """
        Assigns int-casted random value to a specific random parameter.
        """
        self._apply_fun_to_param(owner, name, lambda rv: int(rv.rvs()[0]))

    def _apply_fun_to_all_params(self, fun: Callable[[DiscreteRV], int]):
        """
        Apply function to all random parameters and set values in their owners.
        """
        for owner_id, params in self._owner_id_to_params_rvs.items():
            owner = self._owner_id_to_owner[owner_id]
            for name, rv in params.items():
                value = fun(rv)
                self._set_param_in_owner(owner, name, value)

    def _apply_fun_to_param(
        self, owner: object, name: str, fun: Callable[[DiscreteRV], int]
    ):
        """
        Apply function to a specific random parameter and set value in owner.
        """
        owner_id = id(owner)
        params_rvs = self._owner_id_to_params_rvs[owner_id]
        rv = params_rvs[name]
        value = fun(rv)
        self._set_param_in_owner(owner, name, value)

    def _set_param_in_owner(self, owner: object, name: str, value: int):
        """
        Set the value of a parameter in the given owner object.

        The parameter name determines how the value is assigned:

        1. Names without brackets (e.g., "param") refer to regular attributes.
           The method checks for both the public ("param") and
           private ("_param") forms and verifies only one exists.
           Raises AttributeError otherwise.

        2. Names with brackets (e.g., "param[1][2]") refer to elements in a
           nested iterable attribute. The value is set at the specified index
           path within the owner's (private) attribute.

        Parameters
        ----------
        owner : object
            The object whose parameter is being updated.
        name : str
            The flattened parameter name, possibly containing index brackets.
        value : int
            The value to assign to the target attribute or nested element.
        """
        name, indices = self.parse_flat_param_name(name)
        attr_name = self._resolve_attr_name(owner, name)

        if indices:
            target = getattr(owner, attr_name)
            self.set_nested_value(target, indices, value)
        else:
            setattr(owner, attr_name, value)

    @staticmethod
    def _resolve_attr_name(owner: object, name: str) -> str:
        """
        Return the attribute name (public or private) that exists in the owner.

        If both a private (`_{name}`) and public (`name`) attribute exist, the
        private form takes precedence — typically representing a backing field
        for a property. Raises AttributeError if neither exists.

        Parameters
        ----------
        owner : object
            The object to inspect.
        name : str
            The base attribute name (without underscores or indices).

        Returns
        -------
        str
            The name of the existing attribute ("name" or "_name").

        Raises
        ------
        AttributeError
            If neither form exists on the owner.
        """
        private_name = f"_{name}"
        private_exists = hasattr(owner, private_name)
        public_exists = hasattr(owner, name)

        if private_exists:
            return private_name
        elif public_exists:
            return name
        else:
            owner_name = owner.__class__.__name__
            raise AttributeError(
                f"{owner_name} has no attribute '{name}' or '_{name}'"
            )
