# ДЗ6. Ускорение инференса

[Отчёт, таблицы и графики](report/REPORT.md) · [Сводные результаты 27 замеров](results/)

Конфигурации находятся в `run_*.sh`. Замеры выполнялись на одной A100 80 ГБ через vLLM 0.22.0 и AIPerf 0.13.0. Исходный датасет — `data/requests.jsonl`.

На Linux с Docker и NVIDIA runtime из папки проекта:

```bash
mkdir -p logs results hf-cache
sudo docker build -t nata-hw6 .
```

Затем выполните нужный скрипт, например `bash run_chunks.sh`. Скрипты используют GPU 1 и sudo для Docker. На другой машине укажите доступную GPU. Для повторного замера используйте новое имя папки результатов.

Сводные метрики каждого прогона сохранены в `results/<имя>/profile/profile_export_aiperf.json`.
