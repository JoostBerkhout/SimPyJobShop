import pytest
from pydantic import ValidationError

from simpyjobshop.simheuristics.config import BaseConfig, RunConfig


class TestBaseConfig:
    """Tests for BaseConfig base class."""

    def test_frozen_config(self):
        """
        BaseConfig instances are frozen and cannot be modified after creation.
        """

        class MyConfig(BaseConfig):
            value: int = 10

        config = MyConfig()
        with pytest.raises(ValidationError):
            config.value = 20

    def test_forbid_extra_fields(self):
        """
        BaseConfig forbids extra fields not defined in the model.
        """

        class MyConfig(BaseConfig):
            value: int = 10

        with pytest.raises(ValidationError):
            MyConfig(value=10, extra_field=20)

    def test_strict_mode(self):
        """
        BaseConfig strict mode enforces strict type checking.
        """

        class MyConfig(BaseConfig):
            value: int

        # Strict mode should reject string for int field
        with pytest.raises(ValidationError):
            MyConfig(value="10")


class TestRunConfig:
    """Tests for RunConfig configuration class."""

    def test_valid_config(self):
        """
        RunConfig accepts valid parameters.
        """
        config = RunConfig(time_limit=10, num_workers=4, use_wandb=False)
        assert config.time_limit == 10
        assert config.num_workers == 4
        assert config.use_wandb is False

    def test_time_limit_int(self):
        """
        RunConfig accepts integer time_limit.
        """
        config = RunConfig(time_limit=5, num_workers=1, use_wandb=False)
        assert config.time_limit == 5
        assert isinstance(config.time_limit, int)

    def test_time_limit_float(self):
        """
        RunConfig accepts float time_limit.
        """
        config = RunConfig(time_limit=5.5, num_workers=1, use_wandb=False)
        assert config.time_limit == 5.5
        assert isinstance(config.time_limit, float)

    def test_num_workers_must_be_int(self):
        """
        RunConfig requires num_workers to be an integer.
        """
        with pytest.raises(ValidationError):
            RunConfig(time_limit=10, num_workers=1.5, use_wandb=False)

    def test_use_wandb_must_be_bool(self):
        """
        RunConfig requires use_wandb to be a boolean.
        """
        with pytest.raises(ValidationError):
            RunConfig(time_limit=10, num_workers=1, use_wandb="true")

    def test_missing_required_field(self):
        """
        RunConfig raises ValidationError when required fields are missing.
        """
        with pytest.raises(ValidationError):
            RunConfig(time_limit=10, num_workers=1)

    def test_config_is_frozen(self):
        """
        RunConfig instances are frozen and cannot be modified.
        """
        config = RunConfig(time_limit=10, num_workers=1, use_wandb=False)
        with pytest.raises(ValidationError):
            config.time_limit = 20

    def test_no_extra_fields(self):
        """
        RunConfig forbids extra fields.
        """
        with pytest.raises(ValidationError):
            RunConfig(
                time_limit=10,
                num_workers=1,
                use_wandb=False,
                extra_param="not_allowed",
            )

    def test_negative_time_limit(self):
        """
        RunConfig accepts negative time_limit.

        Note: The config does not enforce positive values for time_limit.
        This test verifies current behavior - consumers are responsible for
        validating sensible values.
        """
        config = RunConfig(time_limit=-1, num_workers=1, use_wandb=False)
        assert config.time_limit == -1

    def test_zero_time_limit(self):
        """
        RunConfig accepts zero time_limit.
        """
        config = RunConfig(time_limit=0, num_workers=1, use_wandb=False)
        assert config.time_limit == 0

    def test_negative_num_workers(self):
        """
        RunConfig accepts negative num_workers.

        Note: The config does not enforce positive values for num_workers.
        This test verifies current behavior - the calling code must ensure
        valid values. Negative workers might be used for special modes.
        """
        config = RunConfig(time_limit=10, num_workers=-1, use_wandb=False)
        assert config.num_workers == -1

    def test_zero_num_workers(self):
        """
        RunConfig accepts zero num_workers.
        """
        config = RunConfig(time_limit=10, num_workers=0, use_wandb=False)
        assert config.num_workers == 0
