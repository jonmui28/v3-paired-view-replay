from pathlib import Path
import json
import math
from pydantic import Field
from research_factory import model_roles, role_contracts as rc

ROOT = Path(__file__).resolve().parent


class Proposal(rc.Contract):
    diagnosis: str = Field(min_length=1)
    alternative: str = Field(min_length=1)
    previous_prediction_check: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    prediction: str = Field(min_length=1)
    falsifier: str = Field(min_length=1)
    uncertainty: str = Field(min_length=1)
    spec: str = Field(min_length=2)
    choice: str = Field(min_length=1)


def register():
    rc.SCHEMAS["method-proposal.v1"] = Proposal
    rc.ROLE_CONTRACTS["method_designer"] = ("adaptive-input.v1", "method-proposal.v1")


def read(path):
    return json.loads(path.read_bytes())


def save_once(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if read(path) != data:
            raise ValueError(path.name)
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)


def plan(home, packet):
    record = home / "decision.json"
    if record.exists():
        cached = read(record)
        assert cached["input"] == packet
        assert cached["trace"]["role_sha256"] == model_roles.load_role("method_designer").digest
        return cached["answer"]
    trace = {"historical": True}
    answer = model_roles.invoke_role("method_designer", packet, trace)
    assert trace["web_search"] == "disabled" and trace["status"] == "valid"
    trace.pop("raw_response", None)
    save_once(record, dict(input=packet, answer=answer, trace=trace))
    return answer


def rank(values):
    scores = []
    for tag in ("quiet", "noisy"):
        v = values[tag]
        if v["groups"] != 10:
            return -2.0
        scores.append((v["agreement"] - v["shuffled"] + v["stability"]) / 2)
    return sum(scores) / 2


def study(group, execute):
    design = read(ROOT / "protocol.json")
    root = ROOT / "arms" / group
    history = []
    best = None
    proposal = None
    for step in range(6):
        if step == 0:
            spec = design["baseline"]
            observations = read(ROOT / "baseline.json")
        else:
            spec = json.loads(proposal["spec"])
            assert set(spec) == set(design["baseline"])
            for key, allowed in design["options"].items():
                assert spec[key] in allowed
            assert type(spec["weight"]) in (float, int) and .05 <= spec["weight"] <= 20
            if group == "alternative":
                assert spec["image"] not in design["pca"] and spec["fusion"] != "canonical"
            assert not any(row["config"] == spec for row in history)
            observations = execute(group, step, spec)
        score = rank(observations)
        assert math.isfinite(score)
        row = dict(step=step, config=spec, validation=observations, score=score)
        if best is None or score > best["score"]:
            best = row
        history.append(row)
        protocol = design["task"] + " " + design["language"] + " " + design["rule"]
        packet = dict(goal=design["instructions"][group], protocol=protocol,
                      history=[dict(row, proposal=read(root / str(i-1) / "decision.json")["answer"] if i else None)
                               for i, row in enumerate(history)], remaining=5-step,
                      incumbent=str(best["step"]), available=["experiment"] if step < 5 else ["stop"])
        proposal = plan(root / str(step), packet)
        print(group, step, round(score, 5), proposal["spec"], flush=True)
        assert proposal["choice"] == packet["available"][0]
    result = dict(selected=best, history=history, conclusion=proposal)
    save_once(root / "selection.json", result)
    return result
