"""The tables and numbers generated into README.md and docs/ match results/."""

import re

from selab.eval import summarize


def test_generated_blocks_match_results():
    tables = summarize.tables(summarize.summarize())
    assert summarize.update_docs(tables, check=True), "run: python -m selab.eval.summarize"


def test_every_block_is_present_and_filled():
    text = "".join(p.read_text(encoding="utf-8") for p in summarize.DOC_FILES if p.exists())
    for name, body in summarize.tables(summarize.summarize()).items():
        found = re.search(rf"<!-- table:{name}:start -->\n(.*?)\n<!-- table:{name}:end -->", text, re.S)
        assert found, f"block {name} is missing"
        assert found.group(1).strip() == body.strip(), f"block {name} is empty or out of date"
