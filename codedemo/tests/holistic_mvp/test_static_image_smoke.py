"""CLI smoke tests that do not require model assets."""

import unittest

from mediapipe.examples.python.holistic_mvp.main import build_parser


class StaticImageSmokeTest(unittest.TestCase):

  def test_parser_accepts_image_mode(self):
    parser = build_parser()
    args = parser.parse_args(
        [
            "image",
            "--model",
            "model.task",
            "--input",
            "input.jpg",
            "--output",
            "output.png",
        ]
    )
    self.assertEqual(args.command, "image")
    self.assertEqual(str(args.model), "model.task")


if __name__ == "__main__":
  unittest.main()
