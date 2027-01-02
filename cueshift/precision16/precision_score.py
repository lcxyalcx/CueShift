"""Score Precision16 using the frozen Free16 scoring engine and an extra precision report."""

import csv
import json
import math
import shutil
import tempfile
from pathlib import Path

from cueshift.free16 import free_score as base
from cueshift.precision16.precision_sweep import (
    CONFIRM,
    MODES,
    PILOT,
    ROOT,
    RULES,
    check_freeze,
    sweep,
)


def read_predecessor():
    # Run the archived scorer in a scratch directory. Share no outputs with the old batch.
    assert RULES["spec"] == base.rules["spec"] and RULES["modes"] == base.modes
    with tempfile.TemporaryDirectory() as tmp:
        old = base.ROOT, base.OUT, base.rules
        try:
            base.ROOT, base.OUT, base.rules = ROOT, Path(tmp), RULES
            base.report()
        finally:
            base.ROOT, base.OUT, base.rules = old
        for table in Path(tmp).glob("*.csv"):
            if table.stem not in ("episodes", "pairs", "families"):
                shutil.copyfile(table, OUT / table.name)
        page = (Path(tmp) / "report.html").read_text(encoding="utf-8")
        # Keep the exact model-visible frames and step annotations of the frozen dashboard.
        data, _ = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])
        for name in ("episodes", "pairs", "families"):
            with (Path(tmp) / (name + ".csv")).open(
                encoding="utf-8-sig", newline=""
            ) as src:
                data["table_" + name] = list(csv.DictReader(src))
        return data


def expand(data):
    assert data["audit"]["radius_mm"] == RULES["radius_mm"]
    assert (
        data["audit"]["totals"]["fresh"] == data["audit"]["totals"]["verified_requests"]
    )
    episodes = data["episodes"]
    for e, line in zip(episodes, data.pop("table_episodes"), strict=True):
        assert e["id"] == line["id"]
        r = base.read(ROOT / e["id"] / "result.json")
        assert r["radius_mm"] == RULES["radius_mm"]
        mm = r["final_error_mm"]
        assert math.isfinite(mm) and mm >= 0
        assert bool(e["physics"]) == (r["gross_physical"] and mm <= r["radius_mm"])
        extra = dict(
            gross=int(r["gross_physical"]), error_mm=mm, radius_mm=r["radius_mm"]
        )
        e.update(extra)
        line.update(extra)
        yield line


def write_tables(data):
    base.table(OUT, "episodes", list(expand(data)))
    old = base.read(PILOT / "calibration" / "initial_frames.json")
    assert len(old) == 32
    references = base.read(ROOT / "reference.json")
    assert len(references) == 16
    for e in data["episodes"]:
        assert e["physics"] <= e["gross"]
    pairs = data.pop("table_pairs")
    for row in pairs:
        for mode in MODES:
            record = next(
                e
                for e in data["episodes"]
                if e["id"] == f"{row['family']}-{row['condition']}-{row['seed']}-{mode}"
            )
            for key in ("physics", "gross", "error_mm"):
                row[mode + "_" + key] = record[key]
        row["same_initial_frame_as_calibration"] = int(
            record["first_rgb"] in old.values()
        )
        ref = next(
            q
            for q in references
            if q["family"] == row["family"]
            and q["variant"] == row["condition"]
            and q["seed"] == int(row["seed"])
        )
        row["reference_physics"] = int(
            ref["physical"] and ref["mm"] <= RULES["radius_mm"]
        )
        row["reference_mm"] = ref["mm"]
    base.table(OUT, "pairs", pairs)
    data["layout_overlap"] = sum(p["same_initial_frame_as_calibration"] for p in pairs)
    data["reference"] = sum(p["reference_physics"] for p in pairs)
    data["feasible"] = sum(
        any(p[k + "_physics"] for k in [*MODES, "reference"]) for p in pairs
    )
    new = [p for p in pairs if not p["same_initial_frame_as_calibration"]]
    data["distinct_frames"] = dict(
        pairs=len(new), **{m: sum(p[m + "_physics"] for p in new) for m in MODES}
    )
    data["concordance"] = {
        f"{a}{b}": sum([t[m + "_physics"] for m in MODES] == [a, b] for t in pairs)
        for a in (0, 1)
        for b in (0, 1)
    }
    assert sum(data["concordance"].values()) == 16
    for s in [*data["by_task"], *data["summary"].values()]:
        mode = s.get("mode") or next(k for k in MODES if data["summary"][k] is s)
        rows = [
            e
            for e in data["episodes"]
            if e["mode"] == mode and ("family" not in s or e["family"] == s["family"])
        ]
        s["gross"] = sum(r["gross"] for r in rows)
        s["precision_misses"] = s["gross"] - s["physics"]
        assert 0 <= s["strict"] <= s["physics"] <= s["gross"] <= len(rows)
    data.pop("table_families")
    base.table(OUT, "families", data["by_task"])
    data["spec"][-1][-1] += f" 终止时同步检查 {RULES['radius_mm']} 毫米精度。"
    data["calibration"] = check_freeze()
    data["validation"] = sweep(data["episodes"], RULES["seeds"])
    data["radius_mm"] = RULES["radius_mm"]
    base.table(
        OUT,
        "sensitivity",
        [
            dict(split=k, **row)
            for k in ("calibration", "validation")
            for row in data[k]
        ],
    )
    for m in MODES:
        assert (
            data["validation"][data["radius_mm"] - 1][m]
            == data["summary"][m]["physics"]
        )


OUT = ROOT / "report"


def main():
    OUT.mkdir(exist_ok=True)
    data = read_predecessor()
    write_tables(data)
    assert data["spec"][-1][0] == "F3"
    html = (Path(__file__).with_name("precision_report.html")).read_text(encoding="utf8")
    if CONFIRM:
        html = (
            html.replace("4 毫米", "3 毫米")
            .replace("4 mm", "3 mm")
            .replace('value="4" step="1"', 'value="3" step="1"')
            .replace(
                "得到 3 mm。随后固定规则，换种子 72、73 重新请求 GPT。新旧各 32 局分开报告。",
                "本档采用 3 mm 容差，种子 74、75。",
            )
            .replace("正式评测　≤", "独立复测　≤")
        )
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    (OUT / "report.html").write_text(
        html.replace("DATA_HERE", payload), encoding="utf8"
    )
    del data["answers"], data["pics"]
    (OUT / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    print("Final", data["validation"][RULES["radius_mm"] - 1], data["concordance"])


if __name__ == "__main__":
    main()
