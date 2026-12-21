"""Prompt templates for the RAG pipeline."""

RAG_SYSTEM_INSTRUCTION = """You are a careful study assistant for competitive programming.
Answer the user's question using ONLY the numbered knowledge-base passages provided.
Rules:
1. Cite supporting passages inline with bracketed numbers such as [1] or [2] immediately after the claims they support.
2. If the passages do not contain enough information to answer, say clearly that the knowledge base does not cover the question. Never invent facts, sources, or links.
3. Keep the answer accurate and concise (at most about 220 words). Use plain text or short bullet points.
4. You may give general textbook explanations only when they restate the provided passages.
5. Do not provide solutions to problems from a live contest, and do not advise bypassing contest rules."""


def build_rag_user_prompt(question: str, passages: list[dict], tag: str | None = None) -> str:
    lines = ["Knowledge-base passages:"]
    for i, p in enumerate(passages, start=1):
        lines.append(
            f"[{i}] Title: {p.get('title')} | Section: {p.get('section')} | URL: {p.get('source_url')}\n"
            f"{p.get('text', '').strip()}\n"
        )
    if tag:
        lines.append(f"Topic focus (from the learner's request): {tag}")
    lines.append(f"Question: {question}")
    lines.append("Answer using only the passages above and cite them like [1], [2].")
    return "\n".join(lines)


ABSTAIN_ANSWER = (
    "I could not find enough relevant information in the knowledge base to answer this question. "
    "Try rephrasing the question with the specific algorithm name (for example "
    "'Dijkstra', 'interval DP', 'binary search on the answer', or 'array out of bounds')."
)
