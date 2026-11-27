# ДЗ7 Квантизация и дистилляция

Отчёт — [REPORT.md](REPORT.md), код и выводы — [homework_compression_student.ipynb](homework_compression_student.ipynb).
Метрики, предсказания, ответы учителя и настройки находятся в `artifacts_compression_hw`.

Веса AWQ MASSIVE и итогового ученика сохранены в [GitHub Release HW7 results](https://github.com/RuNatco/HSE_LLM_HW/releases/tag/hw7-results). Чтобы восстановить их в `artifacts_compression_hw`:

```bash
bash download_checkpoints.sh
```

Нужны Python 3, curl и tar. Скрипт проверяет контрольные суммы частей архивов и всех файлов весов. При обрыве загрузки скачанные части остаются для продолжения.
