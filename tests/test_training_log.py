import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import logging_utils as logs


class TrainingLogTest(unittest.TestCase):
    @patch.dict(os.environ, {logs.DISABLE_FILE_LOG_ENV: "0"})
    def test_daily_log_appends_settings_and_eval_but_keeps_step_output_on_console(self):
        with tempfile.TemporaryDirectory() as directory:
            console = io.StringIO()
            with patch.object(logs, 'LOG_DIR', Path(directory) / 'logs'), contextlib.redirect_stdout(console):
                logs.log_print('Launch command: train.cmd --language english')
                logs.log_print('language:', 'english')
                logs.log_print('step=20 loss=7.0 speed=2.0 steps/s')
                logs.log_print('step=100 eval_loss=6.9')
                logs.log_print('Launch command: train.cmd --language chinese')
            files = list((Path(directory) / 'logs').glob('????????.log'))
            self.assertEqual(len(files), 1)
            text = files[0].read_text(encoding='utf-8')
            self.assertIn('--language english', text)
            self.assertIn('--language chinese', text)
            self.assertIn('language: english', text)
            self.assertIn('step=100 eval_loss=6.9', text)
            self.assertNotIn('speed=', text)
            self.assertIn('speed=', console.getvalue())


if __name__ == '__main__':
    unittest.main()
