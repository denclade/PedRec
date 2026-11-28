"""Tests for dataset / Conti01 path resolution in experiment_path_helper."""
import os
import tempfile
import unittest
from unittest.mock import patch

from pedrec.training.experiments.experiment_path_helper import CONTI01_DIR_ENV, get_experiment_paths


class ExperimentPathHelperTests(unittest.TestCase):
    def test_conti01_uses_populated_env_dir_when_data_root_not_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            share = os.path.join(tmp, "conti01")
            os.makedirs(share)
            open(os.path.join(share, "rt_conti_01_train_FIN.pkl"), "wb").close()
            with patch.dict(os.environ, {CONTI01_DIR_ENV: share, "PEDREC_DATA_DIR": os.path.join(tmp, "data")}):
                paths = get_experiment_paths()
                self.assertEqual(paths.sim_c01_dir, share)
                self.assertEqual(paths.sim_c01_val_dir, share)
                # Explicit data_root stays self-contained (e.g. unit tests, --data-dir).
                explicit = get_experiment_paths(os.path.join(tmp, "other"))
                self.assertEqual(explicit.sim_c01_dir, os.path.join(tmp, "other", "datasets", "Conti01"))
                self.assertEqual(explicit.sim_c01_val_dir, os.path.join(tmp, "other", "datasets", "Conti01"))

    def test_conti01_falls_back_when_env_dir_is_empty_or_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = os.path.join(tmp, "empty")
            os.makedirs(empty)
            data_dir = os.path.join(tmp, "data")
            for value in (empty, os.path.join(tmp, "missing")):
                with patch.dict(os.environ, {CONTI01_DIR_ENV: value, "PEDREC_DATA_DIR": data_dir}):
                    paths = get_experiment_paths()
                    expected = os.path.join(data_dir, "datasets", "Conti01")
                    self.assertEqual(paths.sim_c01_dir, expected)
                    self.assertEqual(paths.sim_c01_val_dir, expected)
