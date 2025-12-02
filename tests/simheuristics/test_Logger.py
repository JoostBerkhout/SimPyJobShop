import sys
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

    def test_report_events(self):
        logger = Logger(use_wandb=False, run_name="test_run_report")
        logger.log_event("alpha")
        logger.log_event("beta")
        report = logger.report_events()
        assert report.startswith("Time (s) | Event\n")
        assert " | alpha\n" in report and " | beta\n" in report

    def test_save_events(self, tmp_path):
        logger = Logger(use_wandb=False, run_name="test_run_save")
        logger.log_event("alpha")
        logger.log_event("beta")
        out_file = tmp_path / "events.log"
        logger.save_events(str(out_file))
        assert out_file.exists()
        content = out_file.read_text(encoding="utf-8")
        assert "Time (s) | Event" in content
        assert " | alpha\n" in content and " | beta\n" in content

    def test_log_metric_without_wandb_logs_event(self):
        logger = Logger(use_wandb=False)
        before_len = len(logger.events)
        logger.log_metric("accuracy", 0.9)
        assert len(logger.events) == before_len + 1
        _, msg = logger.events[-1]
        assert msg == "Metric: accuracy = 0.9 (wandb disabled)"

    def test_log_metric_with_wandb_calls_wandb_log(self, monkeypatch):
        wandb_logged_records = []

        class DummyWandb:
            def log(self, data):
                wandb_logged_records.append(data)

        # monkeypatch: pytest fixture that temporarily modifies state. Here we
        # inject our DummyWandb into sys.modules so that `import wandb` within
        # the Logger resolves to this dummy instead of the real package.
        monkeypatch.setitem(sys.modules, "wandb", DummyWandb())

        logger = Logger(use_wandb=False)
        # Enable WandB behavior without triggering init_wandb
        logger.use_wandb = True

        logger.log_metric("loss", 1.23)

        # Should have called wandb.log exactly once
        assert len(wandb_logged_records) == 1
        wandb_log_entry = wandb_logged_records[0]
        assert isinstance(wandb_log_entry, dict)
        assert "Time (in seconds)" in wandb_log_entry
        assert isinstance(wandb_log_entry["Time (in seconds)"], (int, float))
        assert wandb_log_entry["loss"] == 1.23

        # No event should be added when wandb is enabled
        assert all("Metric:" not in m for _, m in logger.events)

    def test_finish_wandb(self, monkeypatch):
        # Dummy wandb to record logs and finish calls
        wandb_logged_records = []
        wandb_finish_calls = {"count": 0}

        class DummyWandb:
            def log(self, data):
                wandb_logged_records.append(data)

            def finish(self):
                wandb_finish_calls["count"] += 1

        # Route `import wandb` to our dummy within Logger methods
        monkeypatch.setitem(sys.modules, "wandb", DummyWandb())

        logger = Logger(use_wandb=False)
        # Enable WandB behavior without triggering init_wandb
        logger.use_wandb = True

        # Log a metric while WandB is enabled -> should go to wandb.log
        assert len(wandb_logged_records) == 0
        logger.log_metric("acc", 0.5)
        assert len(wandb_logged_records) == 1

        # Now finish the WandB run
        logger.log_event("before finish")
        logger.finish_wandb()
        assert wandb_finish_calls["count"] == 1
        assert logger.use_wandb is False

        # After finishing, log_metric should NOT call wandb.log and instead
        # add an event with the '(wandb disabled)' suffix
        assert len(logger.events) == 1
        logger.log_metric("acc", 0.6)
        assert len(logger.events) == 2
        assert logger.events[-1][1] == "Metric: acc = 0.6 (wandb disabled)"
        assert len(wandb_logged_records) == 1  # unchanged

        # Idempotent finish
        logger.finish_wandb()
        assert logger.use_wandb is False
        assert wandb_finish_calls["count"] == 1
