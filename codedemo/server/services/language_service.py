from __future__ import annotations

from dataclasses import dataclass

from server.api.schemas import GlossToken


@dataclass(slots=True)
class DecodedText:
    decoder_mode: str
    draft_text: str
    gloss_text: str
    text: str


class GlossSequenceLanguageService:
    """Rule-based Traditional Chinese rendering over explicit gloss output."""

    _TOKEN_TO_TEXT = {
        "HELLO": "你好",
        "THANK_YOU": "謝謝",
        "PLEASE": "拜託",
        "TODAY": "今天",
        "WEATHER": "天氣",
        "HOT": "很熱",
        "COLD": "很冷",
        "RAIN": "下雨",
        "YES": "是",
        "NO": "不是",
        "HOW_TO_GO_TAIPEI_101_STATION": "請問怎麼去台北101捷運站？",
        "MY_PHONE_LOST": "我的手機不見了，怎麼辦？",
        "WHERE_IS_THE_RESTROOM": "請問廁所在哪裡？",
        "CANT_EXIT_THE_STATION": "我出不了站，怎麼辦？",
    }
    _EXACT_SEQUENCE_RULES = {
        ("TODAY", "WEATHER", "HOT"): "今天天氣很熱。",
        ("TODAY", "WEATHER", "COLD"): "今天天氣很冷。",
        ("TODAY", "WEATHER", "RAIN"): "今天下雨。",
        ("HELLO",): "你好",
        ("THANK_YOU",): "謝謝",
        ("PLEASE",): "拜託",
        ("YES",): "是",
        ("NO",): "不是",
        ("HOW_TO_GO_TAIPEI_101_STATION",): "請問怎麼去台北101捷運站？",
        ("MY_PHONE_LOST",): "我的手機不見了，怎麼辦？",
        ("WHERE_IS_THE_RESTROOM",): "請問廁所在哪裡？",
        ("CANT_EXIT_THE_STATION",): "我出不了站，怎麼辦？",
    }

    def __init__(self, *, rewrite_confidence_threshold: float = 0.4):
        self._rewrite_confidence_threshold = float(rewrite_confidence_threshold)

    def render_partial(self, gloss_tokens: list[GlossToken]) -> DecodedText:
        gloss_text = self._render_gloss_text(gloss_tokens)
        if not gloss_text:
            return DecodedText(
                decoder_mode="gloss-only",
                draft_text="",
                gloss_text="",
                text="Partial gloss: waiting",
            )

        return DecodedText(
            decoder_mode="gloss-only",
            draft_text="",
            gloss_text=gloss_text,
            text=f"Partial gloss: {gloss_text}",
        )

    def render_final(self, gloss_tokens: list[GlossToken]) -> DecodedText:
        tokens = self._extract_tokens(gloss_tokens)
        gloss_text = " ".join(tokens)
        if not gloss_text:
            return DecodedText(
                decoder_mode="gloss-only",
                draft_text="",
                gloss_text="",
                text="No confident gloss sequence.",
            )

        draft_text = self._render_rule_based_text(gloss_tokens, tokens)
        if draft_text:
            return DecodedText(
                decoder_mode="rule-rewrite",
                draft_text=draft_text,
                gloss_text=gloss_text,
                text=draft_text,
            )

        return DecodedText(
            decoder_mode="gloss-only",
            draft_text="",
            gloss_text=gloss_text,
            text=f"Gloss sequence: {gloss_text}",
        )

    def _render_gloss_text(self, gloss_tokens: list[GlossToken]) -> str:
        return " ".join(self._extract_tokens(gloss_tokens))

    def _extract_tokens(self, gloss_tokens: list[GlossToken]) -> list[str]:
        return [
            token.token
            for token in gloss_tokens[:3]
            if token.token and token.token != "UNKNOWN"
        ]

    def _render_rule_based_text(
        self,
        gloss_tokens: list[GlossToken],
        tokens: list[str],
    ) -> str:
        if not tokens:
            return ""
        if gloss_tokens[0].score < self._rewrite_confidence_threshold:
            return ""

        exact = self._EXACT_SEQUENCE_RULES.get(tuple(tokens))
        if exact:
            return exact

        weather_sentence = self._render_weather_sentence(tokens)
        if weather_sentence:
            return weather_sentence

        if any(token not in self._TOKEN_TO_TEXT for token in tokens):
            return ""

        if len(tokens) == 1:
            return self._TOKEN_TO_TEXT[tokens[0]]

        return "".join(self._TOKEN_TO_TEXT[token] for token in tokens) + "。"

    def _render_weather_sentence(self, tokens: list[str]) -> str:
        if len(tokens) < 3:
            return ""
        if tokens[0] != "TODAY" or tokens[1] != "WEATHER":
            return ""
        tail = tokens[2]
        if tail == "HOT":
            return "今天天氣很熱。"
        if tail == "COLD":
            return "今天天氣很冷。"
        if tail == "RAIN":
            return "今天下雨。"
        return ""
