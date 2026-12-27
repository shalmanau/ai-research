# Какие численные файлы включать в публикацию

Пути указаны относительно каталога learnsource. [Точный перечень](release-list.tsv) содержит относительный путь, размер и SHA-256 каждого включаемого файла. Используйте этот список как разрешительный. Сценарий `python -B release_files.py --verify` проверяет уже записанный перечень, ничего не передавая наружу. Файл создаётся командой `python -B release_files.py`. При передаче отдельной части проверяйте только её строки. Описание выше относится к подготовленным результатам опыта, без выдачи лицензии на внешние материалы.

## Малый набор для чтения отчёта

Берите строки **tables** и **checks**. Это численные сводки, координаты отрывков, одиночные метки, контрольные суммы, открытые заголовки произведений, описания входов и контрольные расчёты. В каталоге learnsource им соответствуют следующие файлы.

* В корне разрешены `cases.tsv`, `cbt-index.csv`, `cbt-map-common.csv`, `cbt-map-common_random.csv`, `cbt-map-rare.csv`, `cbt-source.json`, `cbt-transform.json`, `corpus.json`, `dense-verification.json`, `selection.json`, `smoke.json`, `verified.json`, `verification.json`.
* Для каталогов `pilot`, `development`, `mass-dev`, `dict-dev`, `confirmation`, `reserve`, `phrase`, `trie`, `trie/rank`, `segments`, `routing`, `speed`, `confirmation/source-S` и `reserve/source-S` разрешены указанные в списке `*.csv` и `*.json`. Здесь и ниже вместо S подставляются 21713, 5711 и 8849. Ещё одна категория **coefficients** выделяет из этих файлов журналы обучения и коэффициенты малых моделей.
* Ссылки отчётов на журналы покрывает точный список **checks**. Другие файлы .log оставьте вне публикации.

## Дополнение для проверки по примерам

Для повторного получения таблиц и парных разностей берите также файлы **examples** и **coefficients**. Это численные архивы наблюдений, прогнозов, вероятностей и оценок. Один пример может содержать идентификатор целевого токена и предсказанный идентификатор. Сам текст отрывка не передаётся. У каждого конкретного файла в [перечне](release-list.tsv) указан размер. В фигурных скобках перечислены допустимые варианты имён.

```text
confirmation/source-S/{cbt-common,cbt-common_random,cbt-original,cbt-rare,guard,many-alias,many-alias-capacity,many-clean,test-alias,test-alias-capacity,test-clean}.npz
reserve/source-S/{fresh-alias,fresh-clean,freshguard,wikipedia}.npz
phrase/{books,wikipedia}-S.npz
trie/{books,wikipedia,develop,extra-books,extra-wikipedia}-S.npz
trie/rank/{books,wikipedia,develop,independent}-S.npz
segments/{dev,books,wiki,stories,stream-books,stream-wiki,stream-stories}-S.npz
segments/overlap.npz
segments/pilot-21713.npz
routing/{dev,books,wiki,stories}-S.npz
speed/{dev,books,wiki,stories,speed-prose,speed-wiki}-S.npz
```

Отдельно можно включить отчёты и исходный код `*.md`, `*.py`, `*.sh`, сам `release-list.tsv` и `.gitignore` из этого дерева, кроме cache. Проверка [verify_results.py](verify_results.py) по численным архивам не требует доступа к исходным текстам или исходному декодеру.

## Что исключено

**Не включать** каталог `cache/` целиком, внутренние записи `phrase/*.json.gz`, исходные тексты, файлы .parquet, исходные веса, не перечисленные здесь архивы, локальные журналы вне списка checks и технические каталоги Python. В частности, в .json.gz содержатся токены правильных слов и сведения о предложенных продолжениях. Для аудита финальных таблиц эти промежуточные записи не нужны. Не добавляйте весь каталог общей командой без фильтра. У внешних [источников](sources.md) свои условия использования.
