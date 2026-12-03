# University defense demonstration checklist

1. Confirm branch and show the repository README and architecture diagram.
2. Start LM Studio with the documented Qwen3-4B command and verify the local model ID.
3. Start Streamlit on `127.0.0.1` and show the four workflows.
4. Run an accommodation estimate; explain historical ADR, EUR display, ICP factor and why it is not a live quote.
5. Run sentiment on a clear English review, then show empty/uncertain handling and the weak neutral-class limitation.
6. Ask an English regulatory question; point to the citation ID, official URL, evidence excerpt and conditions.
7. Ask a Russian regulatory question; explain that translation validation is guarded but not a legal guarantee.
8. Run Combined assistant; show that the ML number is computed before/independently of the LLM answer.
9. Submit missing citizenship or an unsupported profile; demonstrate clarification/abstention.
10. Submit prompt-injection text; show that it is refused and no invented citation is displayed.
11. Stop LM Studio temporarily; show service error while ML output remains available; restore the same model.
12. Explain retrieval metrics separately from semantic answer metrics and disclose Phase 6/6B failures.
13. Show reproducibility commands for model export, index rebuild, tests and `pip check`.
14. State explicit gaps: no universal legal coverage, no live-price validation, no authoritative immigration advice, and no exact cross-environment tuning identity.
15. Demonstrate the RU/EN switch, searchable citizenship selector, nightly versus total estimate, and explain that the KGZ/USA Russian visa case safely abstains because the frozen numeric-translation guard rejected the generated output.
