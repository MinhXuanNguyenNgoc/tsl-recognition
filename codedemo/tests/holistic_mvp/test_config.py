"""Config tests for the holistic MVP."""

import unittest

from mediapipe.examples.python.holistic_mvp.config import PRESETS, resolve_preset


class ConfigTest(unittest.TestCase):

  def test_known_presets_resolve(self):
    for name in PRESETS:
      self.assertEqual(resolve_preset(name).name, name)

  def test_unknown_preset_raises(self):
    with self.assertRaises(ValueError):
      resolve_preset("missing")


if __name__ == "__main__":
  unittest.main()
