\# UniAdvisor — Autonomous University Student-Support Agent



An LLM-powered autonomous agent built with \*\*Python\*\*, \*\*LangChain\*\*, \*\*Google Gemini\*\*, and \*\*ChromaDB\*\* for the \*\*AIM414 – Autonomous Intelligent Systems\*\* course.



\## Features

\- \*\*Autonomous Agent Loop:\*\* Visible Perceive → Reason/Plan → Act → Observe → Terminate lifecycle with short-term conversation memory, a maximum iteration limit (`6`), and graceful error handling.

\- \*\*Custom Tools with Pydantic Schemas:\*\*

&#x20; - `calculate\_gpa`: Validates grades and credits and computes semester GPA.

&#x20; - `lookup\_course\_and\_slots`: Queries `data/university.json` for course prerequisites and open advising slots.

&#x20; - `book\_advising\_slot`: Books an advising slot with \*\*human-in-the-loop confirmation (`y/n`)\*\* before modifying data.

\- \*\*RAG Pipeline with Citations:\*\* 10 university policy documents embedded with `models/gemini-embedding-001` and stored in `ChromaDB`, exposed via `search\_university\_policies` with explicit source filenames.

\- \*\*Structured Output:\*\* On-demand Pydantic `SessionSummary` JSON export via the `summary` command.



\## Project Structure

```text

uni-advisor/

├── .env                  # API key (excluded from Git)

├── .gitignore

├── requirements.txt

├── README.md

├── data/

│   ├── university.json   # Courses \& advising slots

│   └── policies/         # 10 university policy .txt documents

├── prompts.py            # Separated system \& summary prompts

├── tools.py              # 3 custom LangChain tools + safety confirmation

├── rag.py                # Document loading, cleaning, chunking, ChromaDB \& RAG tool

└── agent.py              # Main autonomous loop, memory, structured output \& CLI

