# ai-research

[54 гипотезы по девяти направлениям · два слепых голосования и решения совета](selection/round04/)

[Пять исследовательских вопросов · слепой отбор и научная рецензия](selection/round03/)

[Слепой отбор 50 новых гипотез](selection/round02/README.md) · [Карточки и публикации](selection/round02/hypotheses.md)

[Управление исследованиями](research_control/README.md) · [Пример решений трёх ролей](research_control/examples/decisions.json) · [Архив экспериментов](predecode/README.md)

В этой ветке новые исследования проходят отбор перед выделением вычислений. Исследователь формулирует гипотезы, рецензент может отклонить любую из них, научный руководитель выбирает, чему дать время. При превышении лимита локальный процесс останавливается.

Проверка журнала на данных из репозитория не требует модели, API или входа в аккаунт. Нужны Linux, Python 3.11+ и OpenSSH с поддержкой подписей.

~~~sh
python -m research_control replay research_control/examples/decisions.json
python -m unittest discover -s research_control/tests -v
~~~
