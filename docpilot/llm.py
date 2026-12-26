"""Chat-model factory plus a forgiving JSON parser for model outputs."""
import json
import re


def get_llm(settings):
    p = settings.llm_provider.lower()
    if p == "groq":
        from langchain_groq import ChatGroq
        extra = {"reasoning_effort": "low"} if "gpt-oss" in settings.llm_model else {}
        return ChatGroq(model=settings.llm_model, temperature=settings.temperature, max_retries=6, **extra)
    if p == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.llm_model, temperature=settings.temperature)
    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=settings.llm_model, temperature=settings.temperature)
    raise ValueError(f"unknown LLM_PROVIDER: {settings.llm_provider}")


def plain_citations(text: str) -> str:
    """gpt-oss models often cite as 【1】 or 【1†L3-L5】; rewrite those as [1], the format promised to callers."""
    return re.sub(r"\s?【(\d+)(?:†[^】]*)?】", r" [\1]", text)


def as_bool(value) -> bool:
    """True only for a real yes. Models sometimes write "false" as a string, and bool("false") is True."""
    return value is True or (isinstance(value, str) and value.strip().lower() in ("true", "yes"))


def close_brackets(text: str) -> str:
    """Adds closing brackets the model left out. gpt-oss-20b often ends a list inside an object with
    `"last item"}` instead of `"last item"]}`; the content is fine and only the bracket is missing."""
    out, stack, in_string, escaped = [], [], False, False
    for ch in text:
        if in_string:
            in_string = escaped or ch != '"'
            escaped = ch == "\\" and not escaped
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            stack.append("]" if ch == "[" else "}")
        elif ch in "]}":
            while stack and stack[-1] != ch:
                out.append(stack.pop())
            if stack:
                stack.pop()
        out.append(ch)
    return "".join(out) + "".join(reversed(stack))


def parse_json(text: str, default):
    """Extracts the first JSON object/array from a model reply; returns `default` on failure."""
    text = re.sub(r"```(?:json)?", "", text)
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    if not m:
        return default
    for candidate in (m.group(1), close_brackets(m.group(1))):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return default
