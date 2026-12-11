"""Turns reports/<step>.md into out/<name>.html: numbers from out/facts.json, figures from out/fig/."""

import base64
import json
import re
import sys

import markdown

from common import FIG, OUT, ROOT

CSS = """body{font:16px/1.55 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#1f2328}
h1,h2{line-height:1.2}h2{margin-top:2.2rem;border-bottom:1px solid #e5e7eb;padding-bottom:.3rem}
img{max-width:100%}table{border-collapse:collapse;font-size:.9rem}td,th{border-bottom:1px solid #e5e7eb;padding:.3rem .6rem;text-align:left}
.caption{color:#6e7781;font-size:.9rem;margin-top:-.6rem}em{font-style:italic}"""


def build(step: str, name: str) -> str:
    text = (ROOT / "reports" / f"{step}.md").read_text(encoding="utf-8")
    facts = json.loads((OUT / "facts.json").read_text())
    missing = sorted(set(re.findall(r"\{\{(\w+)\}\}", text)) - set(facts))
    if missing:
        raise KeyError(f"numbers missing from facts.json: {missing}")
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: str(facts[m.group(1)]), text)

    def img(m):
        data = base64.b64encode((FIG / f"{m.group(2)}.png").read_bytes()).decode()
        return f"![{m.group(1)}](data:image/png;base64,{data})"

    text = re.sub(r"!\[([^\]]*)\]\(fig:(\w+)\)", img, text)
    body = markdown.markdown(text, extensions=["tables"])
    title = re.search(r"^# (.+)$", text, re.M).group(1)
    page = f"<!doctype html><meta charset=utf-8><title>{title}</title><style>{CSS}</style><main>{body}</main>"
    out = OUT / f"{name}.html"
    out.write_text(page, encoding="utf-8")
    return str(out)


if __name__ == "__main__":
    print(build(*sys.argv[1:3]))
