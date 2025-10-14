import json
import os
from typing import Any, List, TypedDict, Callable, Dict

from flask import current_app, render_template, stream_with_context

from elasticsearch_client import (
    elasticsearch_client,
    get_elasticsearch_chat_message_history,
)
from llm_integrations import get_llm

# Retrieval deps
from langchain_elasticsearch import (
    ElasticsearchStore,
)
from langchain_openai import OpenAIEmbeddings
from langchain.retrievers import EnsembleRetriever
from session_store import get_chroma_db

# LangGraph
from langgraph.graph import StateGraph, START, END
from openai import OpenAI


# Tags expected by the frontend SSE consumer
SESSION_ID_TAG = "[SESSION_ID]"
SOURCE_TAG = "[SOURCE]"
DONE_TAG = "[DONE]"


INDEX = os.getenv("ES_INDEX", "workplace-app-docs")
INDEX_CHAT_HISTORY = os.getenv(
    "ES_INDEX_CHAT_HISTORY", "workplace-app-docs-chat-history"
)
OPENAI_WEB_MODEL = os.getenv("OPENAI_WEB_MODEL", "gpt-4.1-mini")


# Prepare a global ElasticsearchStore (same as in chat.py) for global RAG
openai_api_key = os.getenv("OPENAI_API_KEY")
EMBEDDING_FUNCTION = OpenAIEmbeddings(openai_api_key=openai_api_key)
store = ElasticsearchStore(
    es_connection=elasticsearch_client,
    index_name=INDEX,
    embedding=EMBEDDING_FUNCTION,
    strategy=ElasticsearchStore.ApproxRetrievalStrategy(hybrid=True),
)


class RAGState(TypedDict, total=False):
    question: str
    chat_history: Any
    docs: List[Any]


def _build_retriever():
    """Build a retriever that ensembles session-specific Chroma with global ES."""
    session_store = get_chroma_db()
    if session_store:
        session_retriever = session_store.as_retriever()
        global_retriever = store.as_retriever()
        return EnsembleRetriever(
            retrievers=[session_retriever, global_retriever], weights=[0.5, 0.5]
        )
    else:
        return store.as_retriever()


def _build_graph(retriever):
    """Create a LangGraph that condenses the question and retrieves documents."""
    graph = StateGraph(RAGState)

    def condense(state: RAGState):
        q = state["question"]
        chat_history = state["chat_history"]
        if getattr(chat_history, "messages", []) and len(chat_history.messages) > 0:
            condense_prompt = render_template(
                "condense_question_prompt.txt",
                question=q,
                chat_history=chat_history.messages,
            )
            new_q = get_llm().invoke(condense_prompt).content
        else:
            new_q = q
        return {"question": new_q}

    def retrieve(state: RAGState):
        q = state["question"]
        docs = retriever.invoke(q)
        return {"docs": docs}

    graph.add_node("condense", condense)
    graph.add_node("retrieve", retrieve)
    graph.add_edge(START, "condense")
    graph.add_edge("condense", "retrieve")
    graph.add_edge("retrieve", END)
    return graph.compile()


@stream_with_context
def ask_question_via_graph(question: str, session_id: str):
    """SSE generator that uses a LangGraph for condense+retrieve, then streams the answer."""
    # Yield session id to frontend first
    yield f"data: {SESSION_ID_TAG} {session_id}\n\n"
    current_app.logger.debug("Chat session ID (langgraph): %s", session_id)

    chat_history = get_elasticsearch_chat_message_history(
        INDEX_CHAT_HISTORY, session_id
    )

    # Build retriever and graph for this request
    retriever = _build_retriever()
    compiled = _build_graph(retriever)

    # Run the graph: condense -> retrieve
    state_in: RAGState = {"question": question, "chat_history": chat_history}
    state_out: RAGState = compiled.invoke(state_in)

    final_q = state_out.get("question", question)
    docs = state_out.get("docs", [])

    current_app.logger.debug("Final question: %s", final_q)

    # Stream retrieved sources to the client for citations
    for doc in docs:
        try:
            full_source = doc.metadata.get("source", "")
            source_name = os.path.basename(full_source) if full_source else "Unknown"
            page = int(doc.metadata.get("page", 0)) + 1 if doc.metadata.get("page") is not None else None
            url = ("file://" + full_source + (f"#page={page}" if page else "")) if full_source else None
            doc_source = {
                "name": source_name + (f" (page {page})" if page else ""),
                "page": page,
                "url": url,
                "page_content": getattr(doc, "page_content", ""),
            }
            current_app.logger.debug(
                "Retrieved passage from: %s (Page %s)", full_source, doc.metadata.get("page", "Unknown")
            )
            yield f"data: {SOURCE_TAG} {json.dumps(doc_source)}\n\n"
        except Exception as e:
            current_app.logger.exception("Error preparing source doc for SSE: %s", e)

    # Build RAG prompt and stream the answer tokens
    qa_prompt = render_template("rag_prompt.txt", question=final_q, docs=docs, chat_history=chat_history.messages)
    answer = ""
    for chunk in get_llm().stream(qa_prompt):
        yield f"data: {chunk.content}\n\n"
        answer += chunk.content

    yield f"data: {DONE_TAG}\n\n"

    # Persist to chat history
    chat_history.add_user_message(final_q)
    chat_history.add_ai_message(answer)


# ----------------------------
# Router/Orchestrator Graph
# ----------------------------

class RouteState(TypedDict, total=False):
    question: str
    tool: str


def _build_router_graph():
    """A tiny router graph that chooses a tool for the user's query."""
    graph = StateGraph(RouteState)

    def select_tool(state: RouteState) -> RouteState:
        q = (state.get("question") or "").lower()
        # Simple keyword-based routing for now. Can be replaced with LLM routing.
        web_keywords = [
            "web search",
            "search the web",
            "search online",
            "google this",
            "bing this",
            "research",
            "latest",
            "news",
            "on the web",
            "from the web",
        ]
        if any(k in q for k in web_keywords):
            chosen = "web_search"
        else:
            chosen = "chat_rag"
        return {"tool": chosen}

    graph.add_node("select_tool", select_tool)
    graph.add_edge(START, "select_tool")
    graph.add_edge("select_tool", END)
    return graph.compile()


def _web_search_tool(question: str, session_id: str):
    """OpenAI Web Research tool.

    Steps:
    1) Generate 3 focused search queries from the user's question.
    2) Use OpenAI Responses API with web_search tool to fetch relevant sources.
    3) Stream a synthesized answer (also via web_search-enabled model).
    4) Persist Q&A to chat history.
    """

    from flask import stream_with_context

    def _mk_client() -> OpenAI:
        return OpenAI()

    def _gen_queries(q: str) -> List[str]:
        prompt = (
            "Create exactly 3 concise web search queries that would best help "
            "answer the user's question.\n"
            "Guidelines: be specific, include key entities, avoid redundant phrasing.\n"
            "Return each query on its own line without numbering.\n\n"
            f"User question: {q}"
        )
        # Use the configured chat LLM for robustness; it may be OpenAI or others.
        # If not OpenAI, it's still fine since this step doesn't require web access.
        resp = get_llm(temperature=0.2).invoke(prompt)
        text = getattr(resp, "content", "") or ""
        lines = [ln.strip(" -\t") for ln in text.splitlines() if ln.strip()]
        # Keep at most 3 queries
        out = []
        for ln in lines:
            if not ln:
                continue
            # Remove any leading numbers like "1. ..."
            if ". " in ln[:4]:
                try:
                    int(ln.split(". ", 1)[0])
                    ln = ln.split(". ", 1)[1]
                except Exception:
                    pass
            out.append(ln.strip())
            if len(out) >= 3:
                break
        # Fallback: if parsing failed, just repeat the original question variants
        if not out:
            out = [q, f"latest updates about {q}", f"background information on {q}"]
        return out

    def _extract_text_from_response(resp) -> str:
        # Try convenience output_text if present
        txt = getattr(resp, "output_text", None)
        if isinstance(txt, str) and txt.strip():
            return txt
        # Fallback to concatenating any text segments in output
        try:
            parts = []
            for item in getattr(resp, "output", []) or []:
                for c in getattr(item, "content", []) or []:
                    t = getattr(c, "text", None)
                    if isinstance(t, str):
                        parts.append(t)
            return "".join(parts)
        except Exception:
            return ""

    def _json_from_text(text: str):
        import json as _json
        text = text.strip()
        # Try direct JSON first
        try:
            return _json.loads(text)
        except Exception:
            pass
        # Try to find first JSON array/object delimiters
        start = min([i for i in [text.find("{"), text.find("[")] if i != -1] or [-1])
        if start == -1:
            return None
        # Find matching end by naive approach
        for end in range(len(text), start, -1):
            snippet = text[start:end]
            try:
                return _json.loads(snippet)
            except Exception:
                continue
        return None

    def _gather_sources(client: OpenAI, queries: List[str]) -> List[Dict[str, Any]]:
        sources: Dict[str, Dict[str, Any]] = {}
        for q in queries:
            instructions = (
                "Use web search to retrieve the 3 most relevant, high-quality sources "
                "(news, docs, reputable sites) for the query.\n"
                "Return ONLY a JSON array of objects with keys: title, url, snippet."
            )
            resp = client.responses.create(
                model=OPENAI_WEB_MODEL,
                input=f"Query: {q}\n\n{instructions}",
                tools=[{"type": "web_search_preview_2025_03_11"}],
                tool_choice="auto",
            )
            text = _extract_text_from_response(resp)
            data = _json_from_text(text) or []
            # Normalize
            if isinstance(data, dict):
                data = [data]
            if not isinstance(data, list):
                data = []
            for item in data:
                try:
                    url = (item.get("url") or "").strip()
                    if not url:
                        continue
                    title = (item.get("title") or "Untitled").strip()
                    snippet = (item.get("snippet") or "").strip()
                    if url not in sources:
                        sources[url] = {"title": title, "url": url, "snippet": snippet}
                except Exception:
                    continue
        # Return up to 6 unique sources
        return list(sources.values())[:6]

    @stream_with_context
    def _gen():
        yield f"data: {SESSION_ID_TAG} {session_id}\n\n"

        # 1) Plan queries
        queries = _gen_queries(question)

        # 2) Gather sources via OpenAI web_search
        client = _mk_client()
        try:
            found = _gather_sources(client, queries)
        except Exception as e:
            current_app.logger.exception("Web source gather failed: %s", e)
            found = []

        # Stream sources as [SOURCE]
        for s in found:
            doc_source = {
                "name": s.get("title") or "(web)",
                "page": None,
                "url": s.get("url"),
                "page_content": s.get("snippet") or "",
            }
            yield f"data: {SOURCE_TAG} {json.dumps(doc_source)}\n\n"

        # 3) Stream synthesized answer with web_search enabled
        try:
            instructions = (
                "Answer the user's question using up-to-date, reputable sources. "
                "Use web_search as needed to verify facts and provide citations.\n"
                "Write a concise, accurate answer. After the answer, add a blank line "
                "and a line starting with 'SOURCES:' listing key sources or domains."
            )
            stream = client.responses.stream(
                model=OPENAI_WEB_MODEL,
                input=[
                    {"role": "system", "content": instructions},
                    {
                        "role": "user",
                        "content": (
                            "User question: "
                            + question
                            + "\n\nUse these suggested queries if helpful: "
                            + "; ".join(queries)
                        ),
                    },
                ],
                tools=[{"type": "web_search_preview_2025_03_11"}],
                tool_choice="auto",
            )

            answer = ""
            with stream as s:
                for event in s:
                    et = getattr(event, "type", "")
                    if et == "response.output_text.delta":
                        delta = getattr(event, "delta", "") or ""
                        if delta:
                            yield f"data: {delta}\n\n"
                            answer += delta
                    elif et == "response.error":
                        current_app.logger.error("OpenAI stream error: %s", getattr(event, "error", ""))
                final = s.get_final_response()
        except Exception as e:
            current_app.logger.exception("OpenAI web_search streaming failed: %s", e)
            answer = ""
            final = None

        yield f"data: {DONE_TAG}\n\n"

        # 4) Persist to chat history
        try:
            chat_history = get_elasticsearch_chat_message_history(
                INDEX_CHAT_HISTORY, session_id
            )
            chat_history.add_user_message(question)
            chat_history.add_ai_message(answer)
        except Exception as e:
            current_app.logger.exception("Failed to persist web research chat: %s", e)

    return _gen()


def _tool_map() -> Dict[str, Callable[[str, str], Any]]:
    return {
        "chat_rag": ask_question_via_graph,
        "web_search": _web_search_tool,
    }


@stream_with_context
def handle_question_router(question: str, session_id: str):
    """Entry-point SSE handler: routes query to an appropriate tool stream.

    This keeps streaming semantics consistent by delegating to the selected
    tool's own SSE generator (which is responsible for emitting SESSION_ID).
    """
    router = _build_router_graph()
    route_state: RouteState = router.invoke({"question": question})
    tool_name = route_state.get("tool", "chat_rag")
    tool_fn = _tool_map().get(tool_name, ask_question_via_graph)

    # Delegate streaming to the chosen tool
    for chunk in tool_fn(question, session_id):
        yield chunk
