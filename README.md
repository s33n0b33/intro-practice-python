# Почасовое энергопотребление

Учебный пример на синтетических данных. Исходный CSV содержит 28 суток и четыре намеренно внесённых дефекта. Дни пронумерованы от 1 до 28, часы от 0 до 23. Температура в °C, расход за час в кВт·ч.

Python 3.13. В виртуальном окружении выполните:

    python -m pip install -r requirements.txt
    python -m unittest -v
    python analysis.py

Результаты сохраняются в results. Файл rejected.csv содержит исключённые строки с исходными индексами. Для воспроизведения исходного CSV используйте:

    python -c "from analysis import generate; generate().to_csv('dataset.csv', index=False)"

Исходный код и пояснения подготовлены с помощью OpenAI Codex.
