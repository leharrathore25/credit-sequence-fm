"""Fill demo/template.html with demo data -> docs/index.html (GitHub Pages).

    python scripts/build_demo.py --data demo/demo_data.json
"""
import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def budget() -> dict:
    runs = json.loads((ROOT / "reports/finetune_runs.json").read_text())["amex_runs"]
    labels = {"1%": "1% of labels (3,213 customers)", "5%": "5% of labels (16,062)", "100%": "All labels (321,238)"}
    m = lambda f, k: round(st.mean(runs[f][k]), 4)
    rows = [{"label": labels[f], "xgb": m(f, "XGBoost"), "scratch": m(f, "Transformer, from scratch"),
             "pre": m(f, "Transformer, pretrained"), "blend": m(f, "Blend")} for f in labels]
    gain = rows[0]["pre"] - rows[0]["scratch"]
    return {"rows": rows, "pretrain_gain_1pct": f"+{gain:.3f}"}


def main(data: str, out: str) -> None:
    demo = json.loads(Path(data).read_text())
    html = (ROOT / "demo/template.html").read_text()
    html = html.replace("__DEMO_DATA__", json.dumps(demo, separators=(",", ":")).replace("</", "<\\/"))
    html = html.replace("__BUDGET_DATA__", json.dumps(budget(), separators=(",", ":")))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(html)
    print(f"wrote {out} ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "demo/demo_data.json"))
    ap.add_argument("--out", default=str(ROOT / "docs/index.html"))
    a = ap.parse_args()
    main(a.data, a.out)
