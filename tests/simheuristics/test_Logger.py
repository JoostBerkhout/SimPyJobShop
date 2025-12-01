import time

from simpyjobshop.simheuristics.Logger import Logger


class TestLogger:
    """Tests for the Logger class."""

    def test_default_run_name_and_event_logging(self):
        logger = Logger(use_wandb=False)
        assert logger.run_name.startswith("run_")
        logger.log_event("first")
        time.sleep(0.001)
        logger.log_event("second")
        assert len(logger.events) == 2
        assert logger.events[0][1] == "first"
        assert logger.events[1][1] == "second"
        assert logger.events[1][0] >= logger.events[0][0] + 0.001

    def test_save_events(self, tmp_path):
        logger = Logger(use_wandb=False, run_name="test_run_save")
        logger.log_event("alpha")
        logger.log_event("beta")
        out_file = tmp_path / "events.log"
        path = logger.save_events(str(out_file))
        assert path == str(out_file)
        content = out_file.read_text(encoding="utf-8")
        assert "Time (s) | Event" in content
        assert "alpha" in content and "beta" in content

    def test_finish_wandb(self):
        logger = Logger(use_wandb=False)
        logger.use_wandb = True  # Simulate that wandb was used
        logger.log_event("before finish")
        logger.finish_wandb()
        assert logger.use_wandb is False
        logger.log_event("after finish")
        assert len(logger.events) == 2
        logger.finish_wandb()
        assert logger.use_wandb is False
