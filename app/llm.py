"""Chat-completion wrapper around OpenAI.

Kept separate from the RAG orchestration so the prompt-building logic in
``rag.py`` stays pure and testable.
"""

from __future__ import annotations

from openai import OpenAI

from .config import Settings

SYSTEM_PROMPT = (
    "You are AskDocs, a careful assistant that answers questions using ONLY the "
    "provided context passages. Each passage is labelled like [1], [2]. "
    "Cite the passages you used inline with their numbers, e.g. 'The policy is 30 "
    "days [2].' If the context does not contain the answer, say you don't know "
    "based on the provided documents — do not invent facts."
)


class ChatLLM:
    def __init__(self, settings: Settings):
        self._model = settings.chat_model
        self._client = OpenAI(api_key=settings.openai_api_key)

    def answer(self, question: str, context_block: str) -> str:
        user_content = (
            f"Context passages:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer concisely and cite passage numbers."
        )
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
