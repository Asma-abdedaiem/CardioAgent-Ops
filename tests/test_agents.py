import pytest
from pydantic import ValidationError
from agents.schemas import CardioReport
from agents.nodes import _validate, build_query

GOOD = ('{"audio_finding":"abnormal","confidence":0.9,"summary":"A sufficiently long summary text.",'
        '"recommendations":["Echo"],"cited_sources":[1],"limitations":"Not a diagnosis"}')

def test_valid_report_accepted():
    assert _validate(GOOD, n_chunks=2).audio_finding == "abnormal"

def test_confidence_out_of_range_rejected():
    with pytest.raises(ValidationErvror):
        CardioReport.model_validate_json(GOOD.replace("0.9", "1.7"))

def test_citation_outside_chunks_rejected():
    with pytest.raises(ValueError):
        _validate(GOOD, n_chunks=0)          # cites [1] but nothing was retrieved

def test_malformed_json_rejected():
    with pytest.raises(ValidationError):
        _validate("not json", 2)

def test_query_mentions_user_context():
    assert "dyspnea" in build_query({"label": "abnormal"}, "dyspnea")