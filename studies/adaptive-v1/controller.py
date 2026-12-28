"""Run the v3 adaptive study with an experiment callback bound to a validation worker."""
import itertools
import json
from pathlib import Path

from research_factory.adaptive import AdaptiveStudy
from research_factory.model_roles import invoke_role, load_role


def rank(metrics):
    scores = []
    for tag in ("quiet", "noisy"):
        if metrics[tag + "_groups"] != 10:
            return -2.
        gain = metrics[tag + "_agreement"] - metrics[tag + "_shuffled"]
        scores.append((gain + metrics[tag + "_stability"]) / 2)
    return sum(scores) / len(scores)


def run(root, execute):
    config = json.loads((root / "protocol.json").read_bytes())
    choices = config["options"]
    catalog = {"|".join(map(str, vals)): dict(zip(choices, vals))
               for vals in itertools.product(*choices.values())}
    original = config["baseline"]
    base = next(k for k, spec in catalog.items() if spec == original)
    assert catalog[base] == original
    study = AdaptiveStudy(config["goal"], config["descriptions"] + " IDs: image|trace|trace_weight|fusion. "
                          + config["rule"], base, tuple(k for k in catalog if k != base), 5, rank)

    def measure(n, key):
        result = execute(n, {"model": catalog[key]})
        return {key.removeprefix("model_") + "_" + metric: value
                for key, metrics in result.items() for metric, value in metrics.items()}

    def planner(role, payload, trace):
        n = len(payload["history"])
        cache = root / "rounds" / str(n - 1) / "decision.json"
        if cache.exists():
            saved = json.loads(cache.read_bytes())
            if saved["trace"]["role_sha256"] != load_role(role).digest:
                raise ValueError("Planner changed. Start a new study directory.")
            assert saved["input"] == payload
            return saved["answer"]
        answer = invoke_role(role, payload, trace)
        assert trace["web_search"] == "disabled" and trace["status"] == "valid"
        trace.pop("raw_response", None)
        cache.write_text(json.dumps(dict(input=payload, answer=answer, trace=trace), indent=2))
        print(n, answer["choice"], flush=True)
        return answer

    report = study.run(measure, planner)
    record = dict(baseline=original, selected=catalog[report["selected"]], report=report)
    lock = root / "selection.json"
    if lock.exists():
        assert json.loads(lock.read_bytes()) == record
    else:
        lock.write_text(json.dumps(record, indent=2))
    return record
