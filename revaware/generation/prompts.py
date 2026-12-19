SYSTEM_ANSWER = (
    "You answer numeric questions strictly from the provided evidence chunks. "
    "Follow these rules: (1) if two chunks give different values and none explicitly supersedes the other, abstain with reason 'conflict'; "
    "(2) an explicit supersession wins; (3) a figure limited by 'only in/for ...' is scope-limited: abstain with reason 'scope'; "
    "(4) derived quantities (sum/minimum rules) need every operand value, otherwise abstain with reason 'insufficient_evidence'. "
    "Respond with ONLY a JSON object: "
    '{"state":"value"|"abstain","value":number|null,"reason":str,"claims":[str],'
    '"citations":[{"chunk_id":str,"span":str}]}. Spans must be verbatim substrings of the cited chunk.'
)


def answer_prompt(question: str, chunks) -> str:
    ev = "\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c in chunks)
    return f"Evidence chunks:\n{ev}\n\nQuestion: {question}"
