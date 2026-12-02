# SciAudit · LLM Assignment 2

Сравнение ручной разметки, однопроходной LLM и многошагового агента, проверяющего научные утверждения по полному тексту статьи.

| Статья | Назначение | Участник и компонент |
| --- | --- | --- |
| FrontierCO, ICLR 2026 | Разработка и диагностика | Aleksandr Pochtarev, BM25 и обработка evidence |
| Compute Better Spent, ICML 2024 | Контроль после заморозки настроек | Второй участник, отдельный self-check |

Схемы и синтетические примеры взяты из [шаблона курса](https://github.com/mcpushka/project-repo). В первой поставке лежат код и доля FrontierCO. Данные BTT и `src/self_check.py` добавляются коммитом второго участника из его пакета. В текущем состоянии экспериментальная разметка и результаты ещё не зафиксированы.

## Подготовка

Выполняйте из корня проекта в Python 3.11 или новее. Возьмите исходные версии из `data/contributions/*/paper_sources.jsonl`. Генерация читает все страницы. Текст результата хранится локально по умолчанию. Проверьте числа, колонки, сноски и формулы по оригиналу, включая страницы с ключевыми таблицами и рисунками. Вспомогательные транскрипции описывают несколько сложных блоков и дополняют постраничное извлечение. Сохраните вывод с SHA‑256 PDF в журнал эксперимента.

~~~bash
python -m pip install -r requirements.txt
python scripts/prepare_paper.py --paper frontierco --download
python scripts/prepare_paper.py --paper btt --download
python scripts/assemble_inputs.py
python scripts/assemble_inputs.py --paper frontierco --output-dir outputs/dev
python scripts/assemble_inputs.py --paper btt --output-dir outputs/holdout
~~~

В режиме без загрузки замените `--download` на `--pdf PATH`. После сборки каждый участник самостоятельно заполняет `manual_worksheet.md` для своей статьи и переводит записи в `data/submission/manual.jsonl` по схеме. Файл фиксируется до просмотра машинных ответов. Раздел [журнала защиты](reports/defense_notes.md) содержит подробный порядок.

## Запуск

Установите `SCIAUDIT_MODEL` и `SCIAUDIT_API_KEY` либо `OPENAI_API_KEY` локально. `SCIAUDIT_BASE_URL` принимает корневой URL OpenAI-совместимого Chat Completions API, например `https://api.openai.com/v1`. При поддержке провайдером можно зафиксировать `SCIAUDIT_TEMPERATURE`. При смене модели или настроек используйте новый путь результатов и логов. Для настройки используйте `outputs/dev/inputs.jsonl`, для отложенного прогона — `outputs/holdout/inputs.jsonl`. Общий запуск ниже делается после заморозки конфигурации.

~~~bash
python run.py --method baseline --input data/submission/inputs.jsonl --output outputs/llm_raw.jsonl
python run.py --method agent --input data/submission/inputs.jsonl --output outputs/agent_raw.jsonl
python run.py --method agent --no-self-check --input data/submission/inputs.jsonl --output outputs/agent_ablation.jsonl
python scripts/validate.py --kind input --path data/submission/inputs.jsonl
python scripts/validate.py --kind prediction --path outputs/agent_raw.jsonl --inputs data/submission/inputs.jsonl
~~~

Baseline делает один запрос и при возможности читает всю статью. Для длинного текста есть фиксированный BM25 с ограничением по символам. Агент распределяет тот же допустимый объём исходного текста по найденным блокам, делает один вызов для вердикта и отдельный для перепроверки. Логи содержат кандидатов, ID в контексте, черновой вердикт, фактическое число ответов, токены при наличии и результаты повторной проверки. Задайте одинаковые модель, лимит символов и top-k для сравнения. Полные исходные тексты, ответы модели и записи эксперимента публикуйте с учётом прав на данные.

## После реального запуска и человеческой проверки

Скопируйте неизменённые сырые ответы в `data/submission/`. Отдельно заполните `llm_corrected.jsonl`, `agent_corrected.jsonl`, `reviews.jsonl` и `final_annotations.jsonl`. Технический сбой фиксируется в логе, официальный результат собирается после успешного повторного запуска. Описание форматов находится в PDF и `schemas/`. Желательно сохранить вывод команд в `outputs/`, проверив, что имена сохраняют привязку к версии.

~~~bash
python scripts/check_submission.py --data-dir data/submission
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/llm_raw.jsonl --inputs data/submission/inputs.jsonl --corrected data/submission/llm_corrected.jsonl
python scripts/score.py --gold data/submission/final_annotations.jsonl --pred data/submission/agent_raw.jsonl --inputs data/submission/inputs.jsonl --log logs/agent_raw.jsonl --corrected data/submission/agent_corrected.jsonl
~~~

Для устойчивости соберите approval JSONL с полями `instance_id`, `paraphrase`, `checked_by`, `semantic_equivalence_checked` для восьми разных примеров. `checked_by` — второй участник, подтвердивший смыслосохраняющее перефразирование. Для форматирования скрипт автоматически проверяет сохранность всех токенов и ID. Используйте тот же зафиксированный агент и модель.

~~~bash
python scripts/robustness.py build --inputs data/submission/inputs.jsonl --approvals outputs/robustness_approvals.jsonl
python run.py --method agent --input data/robustness/original_inputs.jsonl --output outputs/robustness_original.jsonl
python run.py --method agent --input data/robustness/inputs.jsonl --output data/robustness/predictions.jsonl
python scripts/robustness.py compare --original outputs/robustness_original.jsonl --variants data/robustness/predictions.jsonl --manifest data/robustness/manifest.jsonl --gold data/submission/final_annotations.jsonl
python -m unittest discover -s tests -v
~~~

Чтобы сдать полученные JSONL, участники добавляют проверенные итоговые файлы явно через `git add -f ...`. Эти каталоги игнорируются при обычном добавлении, чтобы незавершённые прогоны, реплицируемые тексты статей и логи не попали в публичный коммит автоматически.
