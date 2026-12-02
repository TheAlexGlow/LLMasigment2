# SciAudit

Проверка научных утверждений по полному тексту статьи. Сравниваются ручная разметка, однопроходная LLM и агент, который находит фрагменты с помощью BM25, выносит вердикт и перепроверяет его.

Для настройки используется FrontierCO (ICLR 2026), для отложенной оценки — Compute Better Spent (ICML 2024).

## Запуск

Нужен Python 3.11+. Для обращения к модели задайте `SCIAUDIT_MODEL` и `SCIAUDIT_API_KEY` (или `OPENAI_API_KEY`). Для прогона на двух статьях нужны обе папки в `data/contributions/` и модуль `src/self_check.py`.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_paper.py --paper frontierco --download
python scripts/prepare_paper.py --paper btt --download
python scripts/assemble_inputs.py
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output outputs/agent_raw.jsonl
```

Прогнозы сохраняются в `outputs/`, промежуточные шаги — в `logs/`. Метрики считает `scripts/score.py`. Постановка задачи и протокол сравнения описаны в [отчёте](reports/report.md).

Тесты запускаются командой `python -m unittest discover -s tests -v`.
