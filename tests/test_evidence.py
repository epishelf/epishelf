import pytest

from epishelf import DataError, EvidenceRef, Record, RecordStream


def test_future_evidence_cannot_pass_known_label_availability():
    records = RecordStream(
        "label",
        [Record("r", 0, 10, {}, available_at=0, evidence=(EvidenceRef("future-frame", 9),))],
    )
    with pytest.raises(DataError, match="after anchor"):
        records.at(0, causal=True)
    assert len(records.at(9, causal=True)) == 1


def test_prediction_scope_is_not_its_availability():
    records = RecordStream(
        "prediction",
        [Record("p", 10, 11, {}, available_at=0, evidence=(EvidenceRef("past-frame", 0),))],
    )
    assert len(records.at(10, causal=True, available_by=0)) == 1
    observation = RecordStream("actual", [Record("o", 10, 11, {}, available_at=10, evidence=())])
    with pytest.raises(DataError):
        observation.at(10, causal=True, available_by=0)


def test_privileged_and_unresolved_references_are_explicit():
    stream = RecordStream(
        "x",
        [
            Record(
                "r",
                0,
                2,
                {},
                available_at=0,
                evidence=(EvidenceRef("sim-state", 0, privileged=True),),
            )
        ],
    )
    with pytest.raises(DataError):
        stream.at(0, causal=True)
    assert stream.at(0, causal=True, allow_privileged=True)
    unresolved = RecordStream("x", [Record("r", 0, 2, {}, available_at=0, evidence=("opaque-id",))])
    with pytest.raises(DataError):
        unresolved.at(0, causal=True)


def test_negative_time_scope_not_negative_ordinal():
    assert RecordStream("x", [Record("r", -10, 0, {})], clock="time", index_kind="time_ns").at(-1)
    with pytest.raises(DataError):
        RecordStream("x", [Record("r", -10, 0, {})])
