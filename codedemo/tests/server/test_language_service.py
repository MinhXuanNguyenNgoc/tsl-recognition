"""Language-service tests for gloss-to-draft rendering."""

import unittest

from server.api.schemas import GlossToken
from server.services.language_service import GlossSequenceLanguageService


def _token(token: str, score: float = 0.9) -> GlossToken:
  return GlossToken(token=token, score=score)


class LanguageServiceTest(unittest.TestCase):

  def test_render_partial_returns_gloss_only_text(self):
    service = GlossSequenceLanguageService()
    decoded = service.render_partial([_token("TODAY"), _token("WEATHER")])
    self.assertEqual(decoded.decoder_mode, "gloss-only")
    self.assertEqual(decoded.gloss_text, "TODAY WEATHER")
    self.assertEqual(decoded.draft_text, "")
    self.assertIn("Partial gloss:", decoded.text)

  def test_render_final_applies_exact_weather_rule(self):
    service = GlossSequenceLanguageService()
    decoded = service.render_final([
        _token("TODAY"),
        _token("WEATHER"),
        _token("HOT"),
    ])
    self.assertEqual(decoded.decoder_mode, "rule-rewrite")
    self.assertEqual(decoded.gloss_text, "TODAY WEATHER HOT")
    self.assertEqual(decoded.draft_text, "今天天氣很熱。")
    self.assertEqual(decoded.text, "今天天氣很熱。")

  def test_render_final_applies_single_token_rule(self):
    service = GlossSequenceLanguageService()
    decoded = service.render_final([_token("THANK_YOU")])
    self.assertEqual(decoded.decoder_mode, "rule-rewrite")
    self.assertEqual(decoded.draft_text, "謝謝。")

  def test_render_final_falls_back_to_gloss_only_when_low_confidence(self):
    service = GlossSequenceLanguageService(rewrite_confidence_threshold=0.7)
    decoded = service.render_final([
        _token("TODAY", score=0.55),
        _token("WEATHER", score=0.25),
        _token("HOT", score=0.2),
    ])
    self.assertEqual(decoded.decoder_mode, "gloss-only")
    self.assertEqual(decoded.draft_text, "")
    self.assertEqual(decoded.text, "Gloss sequence: TODAY WEATHER HOT")

  def test_render_final_falls_back_to_gloss_only_for_unknown_tokens(self):
    service = GlossSequenceLanguageService()
    decoded = service.render_final([_token("CUSTOM_SIGN")])
    self.assertEqual(decoded.decoder_mode, "gloss-only")
    self.assertEqual(decoded.draft_text, "")
    self.assertEqual(decoded.text, "Gloss sequence: CUSTOM_SIGN")


if __name__ == "__main__":
  unittest.main()
