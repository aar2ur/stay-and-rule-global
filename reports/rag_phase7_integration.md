# Phase 7 — Streamlit, ML and RAG integration

## Implementation

The existing HeroUI-style custom component remains the visual host. The existing price and sentiment workflows were preserved. Two tabs were added to [ui/app.html](../ui/app.html): **Travel & Regulations** and **Combined assistant**. Client lifecycle, tabs, duplicate-submit protection and timeout handling remain in [ui/app.js](../ui/app.js), with responsive rules in [ui/app.css](../ui/app.css).

The Streamlit callback in [app.py](../app.py) now supports four event kinds: `price`, `review`, `rag` and `combined`. RAG service creation is lazy and cached once per process. It loads the latest Phase 6B configuration, reuses the frozen E5/index/client service, and does not start during incomplete input validation. RAG errors return a structured service state without removing a successful ML result.

The combined workflow computes the historical accommodation estimate programmatically through the existing ML pipeline, then runs RAG independently. The LLM never generates price numbers. Existing ADR/ICP disclaimers and historical-estimate wording remain visible.

## Browser verification

Local Streamlit was started at `http://127.0.0.1:8501` and inspected with the actual browser.

- Four tabs rendered: price, sentiment, Travel & Regulations and Combined assistant.
- Travel & Regulations produced a real English answer with citation `Ce22e7d0c` and official source URL.
- The same screen produced a real Russian answer with citation and limitations.
- Combined assistant displayed a programmatic Portugal accommodation estimate (`87.38 EUR/night` in the observed run) together with independent RAG guidance and citation.
- At a 390×844 viewport, all four tabs remained reachable and document width did not exceed the viewport (`scrollWidth=312` in the component context).
- Tab switching preserved the component and rendered the selected panel.
- Duplicate submit protection was observed through disabled buttons while a request was pending.
- After unloading the single approved LM Studio model, the browser showed a structured `service_error` while the ML workflow remained independent. Reloading the same model (`stay-rule-qwen3-4b-q4km`, context 2048, GPU max, parallel 1) restored a grounded answer without changing configuration.
- Native lifecycle tests cover sync/async callback failure, stale replies, retry, timeout and all four form kinds.

## Tests and integrity

- Full regression: **378 passed, 4 existing warnings**.
- `pip check`: clean.
- Protected Phase 3 retrieval and corpus checksums: **0 mismatches**.
- Phase 6 and Phase 6B raw evidence files remain present and were not overwritten.
- No ML, NLP, corpus, retrieval, Phase 6B configuration or methodology changes.
- No new dependency was installed.

## Remaining limitations

- The custom component uses a 120-second client timeout for RAG/combined requests; cold E5/model startup can still feel slow on low-memory hardware.
- LM Studio must be running locally; service errors are intentionally shown as incomplete guidance.
- The UI displays citations and supporting metadata but does not turn them into legal advice or personalized eligibility confirmation.
- Browser verification used representative English/Russian and combined requests, plus unavailable/recovery states; complete 24-question final evaluation was not rerun.

Phase 7 is complete for the approved integration scope. No commit, push or merge was performed.
