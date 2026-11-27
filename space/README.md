---
title: Pramana
emoji: 📜
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
license: mit
short_description: Source-verified Ayurveda answers on AyurParam
startup_duration_timeout: 1h
---

# Pramana: source-verified Ayurveda copilot on AyurParam

Every answer is checked sentence by sentence against passages from the Sushruta and Charaka
Samhitas, and deterministic safety rules run on every question. Code, evaluation and the
technical-clinical report: https://github.com/Rithish-2914/pramana

**About this free demo.** It runs on a CPU-only Space, where AyurParam (2.9B) writes about one
token per second. Answers for the prepared questions were generated in advance on a GPU with the
same pipeline; retrieval, verification and the safety rules run live on every request. Other
questions are answered with verified quotes from the texts, or you can ask for a live AyurParam
run (about 1 to 3 minutes).

Not medical advice. Decision support for qualified practitioners; the classical texts in this
build are not yet clinically verified.
