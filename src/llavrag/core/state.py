"""Judge request content (own wording). The state uses the decision protocol's fields (original_question,
previously_retrieved_evidence[].title/passage); a candidate is a yes/no ("noul") question with candidate_title/passage."""
from __future__ import annotations

import json

QUESTION_TEXT = "Does this passage state a fact needed to answer the question?"
CRITERIA = {
    "none": None,
    "own": {
        "true": "Yes: the passage states a fact needed to answer the question, or a fact that identifies an intermediate "
                "entity on the way to the answer.",
        "false": "No: the passage does not state such a fact itself.",
    },
}


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def state(question: str, evidence: list[dict] = ()) -> str:
    st = {"original_question": question}
    if evidence:
        st["previously_retrieved_evidence"] = [{"title": c["title"], "passage": c["text"]} for c in evidence]
    return dumps(st)


def candidate(chunk: dict, wording: str = "none") -> dict:
    q = {"type": "noul", "instructions": {"question": QUESTION_TEXT, "candidate_title": chunk["title"],
                                          "candidate_passage": chunk["text"]}}
    if CRITERIA[wording]:
        q["criteria"] = CRITERIA[wording]
    return q
