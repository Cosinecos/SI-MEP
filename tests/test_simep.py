from simep.data import QAExample
from simep.scorers import LexicalOverlapScorer
from simep.simep import SimepConfig, SimepPredictor


def test_simep_demo_predicts_context_answer():
    ex = QAExample(
        id="t1",
        question="Where was Einstein born?",
        context="The retrieved passage states that Einstein was born in Ulm.",
        options=["Ulm", "Munich", "Vienna"],
        answer_index=0,
    )
    predictor = SimepPredictor(LexicalOverlapScorer(), SimepConfig(k=3))
    pred = predictor.predict(ex)
    assert pred.pred_index == 0
    assert "OPT_1" in pred.scores
    assert len(pred.diagnostics["worlds"]) == 3


def test_entities_include_options():
    ex = QAExample(
        id="t2",
        question="Who was born in Hawaii?",
        context="The document states that Barack Obama was born in Hawaii.",
        options=["George Bush", "Barack Obama"],
    )
    predictor = SimepPredictor(LexicalOverlapScorer(), SimepConfig(k=1))
    entities = predictor.extractor.extract(ex)
    surfaces = {e.text for e in entities}
    assert "Barack Obama" in surfaces
    assert "George Bush" in surfaces
