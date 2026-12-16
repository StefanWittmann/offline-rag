from offline_rag.okf import topic


def test_topic_greeting_names_the_topic():
    # Concise, subject-line style: the topic title + the size; NO verbose summary sentence.
    g = topic.topic_greeting("Tageszeitenklima in den Tropen", 2, 2)
    assert "Tageszeitenklima in den Tropen" in g
    assert "2 Seiten" in g and "2 Abbildungen" in g
    assert "Frag einfach drauflos" not in g    # the verbose tail is gone


def test_is_identity_intent_positive():
    for q in ["Um was geht es?", "Worum geht es hier?", "Welches Thema?",
              "Gib mir einen Überblick", "Was ist auf den Fotos zu sehen?",
              "Was ist das für ein Dokument?"]:
        assert topic.is_identity_intent(q) is True, q


def test_is_identity_intent_catches_previously_missed_phrasings():
    # Regression (non-product doc identity gap): these common „about"-phrasings were missed, so the
    # overview path never fired and „über was geht es im Dokument?" answered „keine Dokumente
    # hochgeladen". Each of these must now be recognised as an identity/overview question.
    for q in ["Über was geht es im Dokument?", "über was geht es?",
              "Worüber geht es?", "Was steht in dem Dokument?", "Was steht im Dokument?",
              "What is this about?", "What's in the document?",
              "What is in this document?"]:
        assert topic.is_identity_intent(q) is True, q


def test_is_identity_intent_negative():
    for q in ["Welche Temperaturen genau?", "Reifendruck hinten?",
              "Wie lang ist das Motorrad?",
              "Was ist das maximale Drehmoment?", "Was ist das Gewicht?"]:
        assert topic.is_identity_intent(q) is False, q




def test_derive_topic_empty_returns_none():
    assert topic.derive_topic([]) is None
    assert topic.derive_topic(["   ", ""]) is None


def _topic_modell(monkeypatch, *antworten):
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel
    from offline_rag import gebunden
    reste = list(antworten)
    monkeypatch.setattr(gebunden, "modell", lambda: FunctionModel(
        lambda msgs, info: ModelResponse(parts=[TextPart(reste.pop(0))])))


def test_derive_topic_parses_structured_json(monkeypatch):
    _topic_modell(monkeypatch, "TITEL: Tageszeitenklima\nZUSAMMENFASSUNG: Tagesverlauf in den Tropen.")
    out = topic.derive_topic(["Eine Grafik M3 zeigt den Tagesablauf im tropischen Regenwald ..."])
    assert out == {"title": "Tageszeitenklima", "summary": "Tagesverlauf in den Tropen."}


def test_derive_topic_without_title_returns_none(monkeypatch):
    _topic_modell(monkeypatch, *["irgendwas"] * 5)
    assert topic.derive_topic(["x"]) is None


def test_derive_topic_tolerates_bold_keys(monkeypatch):
    _topic_modell(monkeypatch, '**TITEL:** Savannen\n**ZUSAMMENFASSUNG:** X')
    assert topic.derive_topic(["text"]) == {"title": "Savannen", "summary": "X"}
