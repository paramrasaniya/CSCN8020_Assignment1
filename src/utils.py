#!/usr/bin/env python3
"""
utils.py – Logging utility for CSCN8020 Assignment 1.
"""
import logging
import os
import json
import datetime
import numpy as np


class Logger:
    """
    Centralized logging utility.
    Writes timestamped messages to both console and a log file.
    Covers: algorithm start/end times, parameters, iteration progress,
            final value functions, policies, and any warnings.
    """

    def __init__(self, log_dir: str = "logs", log_file: str = "execution.log"):
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, log_file)

        fmt = "%(asctime)s [%(levelname)s] %(message)s"
        handlers = [
            logging.FileHandler(self.log_path, mode="w"),
            logging.StreamHandler(),
        ]
        logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers,
                            force=True)
        self._log = logging.getLogger("CSCN8020")
        self.info("=" * 65)
        self.info("CSCN8020 Assignment 1  |  Execution Log")
        self.info(f"Started: {datetime.datetime.now()}")
        self.info("=" * 65)

    # ── convenience methods ───────────────────────────────────────────────────
    def info(self, msg: str):    self._log.info(msg)
    def warning(self, msg: str): self._log.warning(msg)
    def error(self, msg: str):   self._log.error(msg)

    def log_section(self, title: str):
        self.info("-" * 50)
        self.info(f"  {title}")
        self.info("-" * 50)

    def log_params(self, params: dict):
        self.info("Parameters: " + json.dumps(params, default=str))

    def log_value_fn(self, V: np.ndarray, label: str = "V"):
        self.info(f"{label}:\n"
                  + np.array2string(np.round(V.astype(float), 2),
                                    suppress_small=True))

    def log_policy(self, pi_rows: list, label: str = "Policy"):
        self.info(f"{label}:")
        for row in pi_rows:
            self.info("  " + str(row))

    def done(self, label: str = ""):
        self.info(f"Finished{(' – ' + label) if label else ''}: "
                  f"{datetime.datetime.now()}")
