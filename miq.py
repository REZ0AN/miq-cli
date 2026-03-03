#!/usr/bin/env python3
import asyncio
import hashlib
import json
import os
import sys
import textwrap
import time
from typing import TypedDict, Literal

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.live import Live
from rich.spinner import Spinner
from rich.text import Text

load_dotenv()

# ─── CONFIG ───────────────────────────────────────────────────────────────────
GROQ_API_KEY    = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY  = os.getenv("TAVILY_API_KEY")
CACHE_FILE      = os.getenv("CACHE_FILE")
SESSION_FILE    = os.getenv("SESSION_FILE")  
CACHE_TTL_SECS = int(os.getenv("CACHE_TTL_SECS", 21600))
MEMORY_WINDOW  = int(os.getenv("MEMORY_WINDOW", 5))
MAX_RESULTS    = int(os.getenv("MAX_RESULTS", 5))
MODEL          = os.getenv("MODEL", "llama-3.3-70b-versatile")
INTENT_MODEL   = os.getenv("INTENT_MODEL", "llama-3.1-8b-instant")
QUIT_CMDS      = set(os.getenv("QUIT_CMDS", "quit,exit,q,bye").split(","))
# ──────────────────────────────────────────────────────────────────────────────

if not GROQ_API_KEY or not TAVILY_API_KEY:
    sys.exit("❌  Missing API keys. Set GROQ_API_KEY and TAVILY_API_KEY.")

console     = Console()
llm         = ChatGroq(model=MODEL, temperature=0.3, streaming=True)
intent_llm  = ChatGroq(model=INTENT_MODEL, temperature=0)
search_tool = TavilySearch(max_results=MAX_RESULTS)

Intent = Literal["search", "direct"]


# ─── STATE ────────────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    query:        str
    search_data:  str
    final_prompt: str
    cache_hit:    bool


# ─── SEARCH CACHE ─────────────────────────────────────────────────────────────
def _cache_key(query: str) -> str:
    return hashlib.md5(query.encode()).hexdigest()

def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {}

def get_cached(query: str) -> str | None:
    entry = load_cache().get(_cache_key(query))
    if not entry:
        return None
    if time.time() - entry.get("ts", 0) > CACHE_TTL_SECS:
        return None
    return entry["data"]

def save_cache(query: str, data: str) -> None:
    cache = load_cache()
    cache[_cache_key(query)] = {"data": data, "ts": time.time()}
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f, indent=2)


# ─── SESSION MEMORY ───────────────────────────────────────────────────────────
# Stored format: list of {"role": "user"|"assistant", "content": str}
# We persist the last MEMORY_WINDOW * 2 messages (each turn = 1 user + 1 assistant)

def load_history() -> list[dict]:
    if os.path.exists(SESSION_FILE):
        try:
            with open(SESSION_FILE) as f:
                data = json.load(f)
                return data.get("history", [])
        except (json.JSONDecodeError, OSError):
            pass
    return []

def save_history(history: list[dict]) -> None:
    # Keep only the last MEMORY_WINDOW exchanges (2 messages per exchange)
    trimmed = history[-(MEMORY_WINDOW * 2):]
    with open(SESSION_FILE, "w") as f:
        json.dump({"history": trimmed}, f, indent=2)

def append_turn(history: list[dict], user_msg: str, assistant_msg: str) -> list[dict]:
    history.append({"role": "user",      "content": user_msg})
    history.append({"role": "assistant", "content": assistant_msg})
    return history[-(MEMORY_WINDOW * 2):]   # trim in-memory too

def format_history_for_display(history: list[dict]) -> str:
    """Build a dim summary line of what's in memory."""
    turns = len(history) // 2
    if turns == 0:
        return "no prior context"
    snippets = []
    for i in range(0, len(history), 2):
        q = history[i]["content"][:60].replace("\n", " ")
        snippets.append(f"#{i//2 + 1}: {q}…")
    return f"{turns} turn(s) loaded — " + " | ".join(snippets)


# ─── PROMPTS ──────────────────────────────────────────────────────────────────
INTENT_PROMPT = """\
You are a routing assistant. Classify the user's message into exactly one of:

  search  — needs live web research (market trends, product niches, supplier info,
             pricing, 2026 forecasts, competitor analysis, anything time-sensitive)
  direct  — can be answered from knowledge alone (casual chat, simple definitions,
             quick advice, follow-up clarifications, greetings)

Reply with a single JSON object, nothing else:
{"intent": "search", "reason": "one short sentence"}
or
{"intent": "direct", "reason": "one short sentence"}
"""

SYSTEM_PROMPT = """\
You are a helpful and knowledgeable AI assistant with deep expertise in
marketing, promotional products, branded merchandise, and business strategy.

Answer the user's question naturally and conversationally. If they ask about
trends, niches, or products — provide a richly structured Markdown report.
If they ask something general or casual — just answer helpfully and concisely.

Always respond in clean Markdown so the output renders well in a terminal.
"""

def build_prompt(query: str, search_data: str) -> str:
    if search_data:
        return textwrap.dedent(f"""\
            ## User Question
            {query}

            ## Live Research Data (use as supporting context)
            {search_data}

            ---
            Answer the user's question thoroughly. Structure with clear Markdown
            sections for research/trend questions; keep it concise for casual ones.
        """)
    return query


# ─── INTENT DETECTION ─────────────────────────────────────────────────────────
async def detect_intent(query: str) -> Intent:
    try:
        resp = await intent_llm.ainvoke([
            ("system", INTENT_PROMPT),
            ("human", query),
        ])
        data   = json.loads(resp.content.strip())
        intent = data.get("intent", "direct")
        reason = data.get("reason", "")
        console.print(f"[dim]intent=[bold]{intent}[/bold]  reason={reason}[/dim]")
        return intent if intent in ("search", "direct") else "direct"
    except Exception as e:
        console.print(f"[dim yellow]Intent detection failed ({e}), defaulting to direct[/dim yellow]")
        return "direct"


# ─── GRAPH NODE ───────────────────────────────────────────────────────────────
def research_node(state: AgentState) -> dict:
    query  = f"2026 promotional product trends {state['query']}"
    cached = get_cached(query)
    hit    = cached is not None

    if hit:
        data = cached
    else:
        with console.status("[bold cyan]Searching the web…[/bold cyan]", spinner="dots"):
            raw = search_tool.invoke({"query": query})
        data = (
            "\n\n".join(
                f"[{i+1}] {r.get('title','')}\n{r.get('content','')}"
                for i, r in enumerate(raw)
            ) if isinstance(raw, list) else str(raw)
        )
        save_cache(query, data)

    return {
        "search_data":  data,
        "final_prompt": build_prompt(state["query"], data),
        "cache_hit":    hit,
    }


# ─── GRAPH ────────────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("researcher", research_node)
    g.set_entry_point("researcher")
    g.add_edge("researcher", END)
    return g.compile()

graph = build_graph()


# ─── SINGLE QUERY HANDLER ─────────────────────────────────────────────────────
async def handle_query(query: str, session: int, history: list[dict]) -> str | None:
    """Returns the assistant reply (to be saved into history), or None on error."""
    console.print(f"[dim]Query #{session}[/dim]")

    # ── Intent ────────────────────────────────────────────────────────────────
    intent = await detect_intent(query)

    # ── Research (optional) ───────────────────────────────────────────────────
    if intent == "search":
        try:
            result = graph.invoke({
                "query": query, "search_data": "",
                "final_prompt": "", "cache_hit": False
            })
        except Exception as e:
            console.print(f"[red]❌  Research failed: {e}[/red]")
            return None
        src = "[dim](cached)[/dim]" if result["cache_hit"] else "[green](live)[/green]"
        console.print(f"[green]✅  Research complete[/green] {src}")
        final_prompt = result["final_prompt"]
    else:
        final_prompt = build_prompt(query, "")

    # ── Build message list: system + history + current turn ───────────────────
    # History gives the model memory of the last MEMORY_WINDOW exchanges.
    # Each entry is already {"role": ..., "content": ...} which LangChain accepts.
    messages = (
        [("system", SYSTEM_PROMPT)]
        + [(m["role"], m["content"]) for m in history]
        + [("human", final_prompt)]
    )

    # ── Stream ────────────────────────────────────────────────────────────────
    buffer = ""
    start  = time.perf_counter()

    with Live(
        Spinner("dots", text=Text(" Thinking…", style="bold cyan")),
        console=console,
        refresh_per_second=12,
        transient=True,
    ) as live:
        try:
            async for chunk in llm.astream(messages):
                if chunk.content:
                    buffer += chunk.content
                    live.update(Spinner("dots", text=Text(
                        f" Thinking… {len(buffer.split())} words", style="bold cyan"
                    )))
        except Exception as e:
            err = str(e)
            if "429" in err or "rate" in err.lower():
                console.print("\n[yellow]⚠️  Rate limit hit. Wait ~60 s and retry.[/yellow]")
            elif "quota" in err.lower():
                console.print("\n[yellow]⚠️  Quota exhausted. Check your billing dashboard.[/yellow]")
            else:
                console.print(f"\n[red]❌  Streaming error: {e}[/red]")
            return None

    console.print(Markdown(buffer))
    elapsed = time.perf_counter() - start
    console.print(Rule(f"[bold green]Done · {len(buffer):,} chars · {elapsed:.1f}s[/bold green]"))
    return buffer


# ─── MAIN LOOP ────────────────────────────────────────────────────────────────
async def main() -> None:
    # Load persisted history from previous runs
    history = load_history()
    ctx_summary = format_history_for_display(history)

    console.print(Panel.fit(
        f"[bold cyan]Market Intelligence Agent[/bold cyan]  ·  [dim]{MODEL}[/dim]\n"
        f"[dim]Ask me anything — trends, niches, strategy, or general questions.\n"
        f"Memory: {ctx_summary}\n"
        f"Type 'quit' to exit  ·  'clear' to wipe memory[/dim]",
        border_style="cyan"
    ))

    session = 0
    while True:
        try:
            query = console.input("\n[bold cyan]You > [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            history = []
            save_history(history)
            console.print("[dim]🗑  Memory cleared.[/dim]")
            break

        if not query:
            continue
        if query.lower() in QUIT_CMDS:
            history = []
            save_history(history)
            console.print("[dim]🗑  Memory cleared.[/dim]")
            break
        if query.lower() == "clear":
            history = []
            save_history(history)
            console.print("[dim]🗑  Memory cleared.[/dim]")
            continue

        session += 1
        reply = await handle_query(query, session, history)

        if reply:
            # Persist this turn into history
            history = append_turn(history, query, reply)
            save_history(history)

    console.print(Panel.fit(
        f"[bold cyan]👋  Goodbye! Ran {session} quer{'y' if session == 1 else 'ies'} this session.[/bold cyan]",
        border_style="cyan"
    ))


if __name__ == "__main__":
    asyncio.run(main())