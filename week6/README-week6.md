# FinSight AI — Week 6: Memory + RAG

## What this week adds

**Part 1 — FAISS Long-Term Memory**
Every report gets embedded and stored in a local vector index.
Future queries retrieve relevant past reports and inject them
as context — this is RAG (Retrieval-Augmented Generation).

**Part 2 — Session Short-Term Memory**
The orchestrator remembers what was discussed within one session.
Follow-up questions like "What about their risk?" automatically
resolve to the stock last discussed.

**Part 3 — Updated Agents**
All agents updated to read from and write to both memory systems.

---

## Folder structure

```
week6/
├── memory/
│   ├── vector_store.py      # PART 1: FAISS embed + store + search
│   └── session_memory.py    # PART 2: in-session conversation tracker
├── agents/
│   ├── orchestrator.py      # uses session memory for follow-ups
│   ├── research_agent.py    # searches FAISS before DB query
│   ├── analysis_agent.py    # unchanged from week5
│   └── report_agent.py      # stores report to FAISS after writing
├── tools/
│   ├── db_tools.py
│   └── ml_tools.py
├── db/
│   └── database.py
├── vector_store/            # FAISS index saved here after first report
├── saved_models/            # paste from week3
└── run_agent.py             # interactive CLI with new memory commands
```

---

## Setup

1. Copy your files:
   cp /path/to/finsight.db week6/db/finsight.db
   cp week3/saved_models/* week6/saved_models/

2. Copy .env.example to .env and add your OpenAI key

3. Install:
   pip install -r requirements-week6.txt

---

## Run

   python run_agent.py

## New CLI commands

   memory   shows how many reports are stored in FAISS
   session  shows current session state
   history  shows all questions asked this session
   reset    clears session memory

---

## What memory looks like in action

  You: Analyse TCS
  [Research Agent] No past reports found — fresh analysis
  [Report Agent] Report stored in FAISS

  You: Analyse TCS                    ← ask again
  [Research Agent] Found 1 past report for TCS.NS
  [Report Agent] Report references prior analysis

  You: What about their risk?         ← no symbol mentioned
  [SessionMemory] Follow-up detected. Using: TCS.NS
  [Research Agent] Found 1 past report for TCS.NS
