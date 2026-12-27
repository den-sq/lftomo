from datetime import datetime, timedelta
import io
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from lftomo.util.log import LOG, Logger, log


HEADER = f'{"TYPE":6}|{"STEP":20}|{"TIMESTAMP":^32}|{"ELAPSED":^15}|{"RSS":^10}|{"AVAIL":^10}| STATEMENT \n'


def test_LOG():
	assert LOG.SILENT == 0
	assert LOG.TIME | LOG.WARN == 12
	assert LOG.STATUS | LOG.DEBUG == 34
	assert LOG.ERROR.color == "red"
	assert str(LOG.INFO) == "INFO"


def attach_test(step, pid):
	assert pid == os.getpid()


def test_log(capfd, tmp_path):
	assert isinstance(log, Logger)
	log_dir = tmp_path / "testlog"
	log.set_logdir(log_dir)
	assert log_dir.exists()

	# Header Test
	log.header()
	out, err = capfd.readouterr()
	assert out == HEADER
	assert err == ""

	# stdout write test
	log.write(step="LOG TEST", statement="LOG TEST", log_level=LOG.STATUS)
	out, err = capfd.readouterr()
	assert out[:28] == F"STATUS|{'LOG TEST':20}|"
	assert out[-10:] == "LOG TEST\"\n"
	assert err == ""

	# Attach func for testing attach calls.
	log.attach_func(attach_test)

	# stderr write test
	log.write(step="LOG TEST", statement="ERROR TEST", log_level=LOG.ERROR)
	out, err = capfd.readouterr()
	assert err[:28] == F"ERROR |{'LOG TEST':20}|"
	assert err[-12:] == "ERROR TEST\"\n"
	assert out == ""

	# dump tests
	log.dump("Ignore Me", use_color=True)
	out, err = capfd.readouterr()
	assert out == "Ignore Me\n"
	assert err == ""

	log.dump("Still Ignore Me", log_level=LOG.ERROR)
	out, err = capfd.readouterr()
	assert err == "Still Ignore Me\n"
	assert out == ""

	log.footer()
	out, err = capfd.readouterr()
	assert err == ""
	assert out[:28] == F"TIME  |{'COMPLETED':20}|"

	log.footer(error=FileNotFoundError("Ignore Me"))
	out, err = capfd.readouterr()
	assert err == ""
	assert out[:28] == F"TIME  |{'ERRORED':20}|"
	assert out[-12:] == "\"Ignore Me\"\n"


def test_confirm(monkeypatch, tmp_path):
	new_log = Logger(log_screen={
				"stdout": LOG.STATUS | LOG.TIME | LOG.INFO | LOG.DEBUG,
				"stderr": LOG.ERROR | LOG.WARN
			}, log_files={
				"general": (tmp_path / f"imaging_log_{datetime.now()}.txt", ~(LOG.INFO))
			})

	# Attach func for testing attach calls.
	new_log.attach_func(attach_test)

	# Created Header Test
	new_log.header()

	# Confirmation prompt testing.
	monkeypatch.setattr('sys.stdin', io.StringIO("Y\n"))
	assert new_log.confirm("LOG TEST", "Accept Test")
	monkeypatch.setattr('sys.stdin', io.StringIO("N\n"))
	assert not new_log.confirm("LOG TEST", "Reject Test")

	# General prompt testing
	monkeypatch.setattr('sys.stdin', io.StringIO("My Hat\n"))
	assert new_log.prompt("PROMPT TEST", "What is on my head?") == "My Hat"


def test_out_set(capfd, tmp_path):
	new_log = Logger(log_screen={
				"stdout": None,
				"stderr": LOG.ERROR | LOG.WARN
			}, log_files={
				"general": (tmp_path / f"imaging_log_{datetime.now()}.txt", ~(LOG.INFO))
			})

	x = io.StringIO()
	new_log.header(out=x)
	out, err = capfd.readouterr()
	assert x.getvalue() == HEADER
	assert out == ""
	assert err == ""

	new_log.header()
	out, err = capfd.readouterr()
	assert out == ""
	assert err == HEADER

	x = io.StringIO()
	new_log.dump("Ignore Me", out=x)
	assert x.getvalue() == "Ignore Me\n"

	x = io.StringIO()
	try:
		raise ValueError("bad input")
	except ValueError:
		new_log.write("LOG EXC TEST", "Failure", log_level=LOG.INFO, write_tb=True, out=x)

	assert x.getvalue()[:28] == F"INFO  |{'LOG EXC TEST':20}|"
	assert len(x.getvalue().splitlines()) == 1
	statement = json.loads(x.getvalue().split("|", 6)[6])
	assert statement.startswith("Failure\nTraceback (most recent call last):")
	assert "in test_out_set" in statement
	assert statement.endswith("ValueError: bad input\n")


def test_log_line_round_trips_statement_and_reports_time_and_memory():
	logger = Logger(log_files={})
	step = "a.very.long.stage.name.over.twenty"
	statement = 'a "quote" | path\\name\nnext line'
	now = logger.script_start + timedelta(days=4, hours=5, minutes=2, seconds=3, microseconds=7)
	out = io.StringIO()
	with patch("lftomo.util.log.datetime") as clock, patch("lftomo.util.log.psutil") as memory:
		clock.now.return_value = now
		memory.Process.return_value.memory_info.return_value = SimpleNamespace(rss=5 * 2**28)
		memory.virtual_memory.return_value = SimpleNamespace(available=15 * 2**29)
		logger.write(step, statement, out=out)
	line, = out.getvalue().splitlines()
	level, name, timestamp, elapsed, rss, avail, message = line.split("|", 6)
	assert level.strip() == "TIME"
	assert name == step
	assert datetime.fromisoformat(timestamp) == now.astimezone()
	assert elapsed == "101:02:03.000007"
	assert (rss, avail) == ("0001.25GiB", "0007.50GiB")
	assert json.loads(message) == statement


def test_default_file_filter(tmp_path):
	logger = Logger()
	logger.set_logdir(tmp_path)
	for level in LOG:
		logger.write("filter", "test", level)
	path, = tmp_path.glob("imaging_log_*.txt")
	assert [line.split("|")[0].strip() for line in path.read_text().splitlines()] == [
		"ERROR", "STATUS", "TIME", "WARN",
	]
