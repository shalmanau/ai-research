# Реестр ссылок

- Авторский репозиторий https://github.com/shalmanau/ai-research
- История запусков https://www.kaggle.com/code/vompyz
- Прошлое исследование на этом компьютере /workspace/frontier
- https://huggingface.co/datasets/rajpurkar/squad
- https://huggingface.co/datasets/google/xquad
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct

Ревизии в коде. Статьи и их описания отдельно в literature.
- https://huggingface.co/datasets/pminervini/NQ-Swap
- https://huggingface.co/datasets/kuznetsoffandrey/sberquad
- https://huggingface.co/distilbert/distilbert-base-uncased-distilled-squad
- https://huggingface.co/HuggingFaceTB/SmolLM2-135M
- https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
- https://huggingface.co/datasets/Salesforce/wikitext
- https://huggingface.co/datasets/fancyzhx/ag_news
- https://huggingface.co/datasets/mteb/amazon_massive_scenario
- https://huggingface.co/datasets/mteb/amazon_massive_intent
- https://huggingface.co/datasets/mteb/tatoeba-bitext-mining
- https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- https://huggingface.co/BAAI/bge-small-zh-v1.5
- https://huggingface.co/cointegrated/rubert-tiny2

## Тексты и правки
- https://www.cl.cam.ac.uk/research/nl/bea2019st/
- https://www.dcs.bbk.ac.uk/~ROGER/corpora.html
- https://huggingface.co/datasets/chirunder/github_typo_corrections
- https://github.com/wolfgarbe/SymSpell
- https://huggingface.co/datasets/deepmind/pg19
- https://arxiv.org/abs/2204.12052
- https://arxiv.org/abs/2603.23507

## Маршруты и сопоставления
- https://arxiv.org/abs/2601.22852
- https://arxiv.org/abs/2611.19127
- https://arxiv.org/abs/2211.16750
- https://arxiv.org/abs/2004.08097
- https://arxiv.org/abs/2505.17741
- Более подробные аннотации в literature/

## Движение и почерк
- https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset
- https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps
- https://huggingface.co/datasets/ylecun/mnist
- https://huggingface.co/datasets/zalando-datasets/fashion_mnist
- https://huggingface.co/datasets/uoft-cs/cifar10
- https://huggingface.co/datasets/ufldl-stanford/svhn
- https://arxiv.org/abs/2311.13595
- https://arxiv.org/abs/2610.08991
- https://arxiv.org/abs/1102.0075
- https://arxiv.org/abs/1701.08826
- https://arxiv.org/abs/2612.10330
- https://arxiv.org/abs/2612.09098

## Движение и оптимизация преобразований

- https://archive.ics.uci.edu/dataset/305/realdisp+activity+recognition+dataset
- https://doi.org/10.24432/C5GP6D
- https://doi.org/10.3390/s140609995
- https://doi.org/10.3390/s18010302
- https://doi.org/10.1109/ACCESS.2021.3105801
- https://doi.org/10.1109/JIOT.2020.3044754
- https://arxiv.org/abs/2608.15621
- https://github.com/mbaek01/TRI-HAR
- https://arxiv.org/abs/2112.14204
- https://arxiv.org/abs/2204.04099
- https://doi.org/10.1137/S0895479898340299
- https://doi.org/10.1137/20M1363388
- https://arxiv.org/abs/1809.03554

## Дополнительные модели и наборы

- [Сжатие блоков и сравнение с известными методами](../literature/bypass.md).
- [Модель TinyStories с 8 итерациями](https://huggingface.co/KrzysztofZawisla/looped-lm-tinystories-55M/tree/b6f979b438e1b0a33160fb900078f9153e1eb71e). [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
- [Общая пара блоков Llama с 10 итерациями](https://huggingface.co/Mihara-bot/LoopLM-Llama3Arch-2x10-Muon/tree/a61a18bab07d1f2fd09aa59fa76a47a17185aeb8).
- [IFM 5 итераций](https://huggingface.co/IFM/LoopedLM-P2-huginn-s-fixed-r5/tree/17cdf78e0d9fd8d19bba07ed800875e1de5675fd).
- [Сравнение с экстраполяцией скрытого состояния LoopCD](https://arxiv.org/abs/2610.02185).

## Время в циклических моделях

- [Веса из работы Zhuang и соавторов](https://huggingface.co/collections/Mihara-bot/looplm-6adb1ec6f2a375233207cfba), [статья](https://arxiv.org/abs/2609.36636), [файлы и SHA](../native/basepins.py).
- [Модель Lee с циклом 2×8](https://huggingface.co/ml-ryanlee/ldepth-looped-2x8-1e18-d896/tree/68428af5d4f9011d99d7d38f289d4fc643b56847), [статья](https://arxiv.org/abs/2605.09165).
- [Предшественники в изучении очень больших активаций](../literature/timer.md), [механизмы пропуска проходов](../literature/native_loops.md).

- [Прямые сравнения с Late Entry и SinkLoop](../literature/headstart.md) и [масштабирование по позициям](../literature/dilation.md).
- [Программа отбора 63 файлов с ревизиями и описанием весов](../literature/checkpoints.md).
- [Точные источники и ревизии испытаний на продолжение](../native/external.py) и [TinyStories для обучения](../budget/corpora.py).
- [Формула TAPS и настройка на задачах языка](https://arxiv.org/pdf/2609.36653#page=5), [настройка шага при обучении](https://arxiv.org/abs/2606.18524), [схемы с динамической глубиной](https://arxiv.org/abs/2610.12582).
- [Матричная задача с независимыми системами координат](../literature/ae.md), [порог для одной итерации опорного метода в гауссовой модели](../literature/ae_bound.md).
- [Ранние работы о подстановке усреднённых сообщений](../literature/ai.md), включая [InsertQuant](https://arxiv.org/abs/2606.02288), [роль V у зрительных трансформеров](https://arxiv.org/abs/2606.08105) и [контроль нулевых значений в Qwen3](https://arxiv.org/abs/2602.01203).
- [Непрерывная модель Pre-LN](https://arxiv.org/abs/2510.22026), [однородная динамика и моменты событий](https://arxiv.org/abs/0806.0709).
- [Точные источники по линейным поправкам к ключам и значениям](../literature/ak.md), [интервальная проверка масштабирования](../literature/aj.md), [схема проверки влияния знаков](../literature/ag.md).
- [Модель, исходная проверка и SHA-256 для опыта с одним токеном](../data/hstart/manifest.json), [независимая проверка](../logs/aa-independent).

Для проверки длинного контекста используются [PG-19 test](https://huggingface.co/datasets/emozilla/pg19-test/tree/c5e39bf32e33f9111323aa68d7d9000d22722035) и абзацы [SberQuAD](https://huggingface.co/datasets/kuznetsoffandrey/sberquad/tree/deb870ee29b280657470f2c3851e9b23899fdbc3). Сопоставления с [FTP](https://arxiv.org/abs/2412.11494), [GateSkip](https://arxiv.org/abs/2510.13876) и другими способами пропуска вычислений собраны в [AP](../literature/ap.md). Связь между операторами накопления предыдущих ветвей и [S4S](https://arxiv.org/abs/2502.17423) рассмотрена в [AO](../literature/ao.md).

### Естественные задания на восстановление пропущенного слова и контроль связей

* [LAMBADA, формат OpenAI](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4) и [CIMeC test и validation](https://huggingface.co/datasets/cimec/lambada/tree/5953bd97664b64b95754f299b2309ecfbfbe81b9).
* [Название сущности и существительное в CBT](https://huggingface.co/datasets/cam-cst/cbt/tree/72b5c46b1248e3316360f0f2f0b2c39e773b68e4), [статья](https://arxiv.org/abs/1511.02301).
* [MIB, Indirect Object Identification](https://huggingface.co/datasets/mib-bench/ioi/tree/e5f3468f3af4c0883be35cd3bced8c711c95d286). [Разбор цепи IOI в GPT-2](https://arxiv.org/abs/2211.00593).

Для BO используется [репозиторий IFM Ouro](https://huggingface.co/IFM/LoopedLM-P1-dense-ouro-336b/tree/e87db19b5e9d5bc188ca2230e0299f260ba579ee). [Границы и раскодировка входов шести задач](../reports/native/ourdata/roundtrip.json). Источники и совпадения в [выборках LAMBADA](../literature/bj-sources.txt). Проверка на [именах и существительных из книг](../native/choicedata.py).

Для BO и BP взяты [кинорецензии IMDb](https://huggingface.co/datasets/stanfordnlp/imdb/tree/e6281661ce1c48d982bc483cf8a173c1bbeb5d31), [американские законопроекты BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f), [новости XSum](https://huggingface.co/datasets/EdinburghNLP/xsum/tree/7d4d486c2f8ef850b1a11aead99b894ff3dd7da9). В репозиторий входят номера выбранных документов и проверки целостности без исходных текстов.

## Распределение времени рассуждения. С 20:17 UTC

- [Ouro 1.4B Thinking, код и веса](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking/tree/3aaa2224253a92ca45cf2e3d427c360e1ef9c93d) и [Ouro 2.6B Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking/tree/f1edd81e7ac41355db670500ceaf204e0f73af68). Номер прохода задаёт отдельный индекс кэша. Модель IFM прежней серии устроена иначе.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) и [ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453). Первичный анализ на train.
- [Do Loops Count as Reasoning Steps?](https://arxiv.org/abs/2612.25599), рис. 10. Увеличение токенов против увеличения числа повторов для Inkling-V.
- [SAND](https://arxiv.org/abs/2612.35187), [SABER](https://arxiv.org/abs/2608.27963), [EAT](https://arxiv.org/abs/2509.26522), [CoDE-Stop](https://arxiv.org/abs/2604.04930). Две ветви ответа, текстовая провокация, траектория энтропии и уверенности.
- [When Does Learning to Stop Help?](https://arxiv.org/abs/2606.30852), [When Does Adaptive Halting Win?](https://arxiv.org/abs/2611.02333). Обязательно учитывать затраты на диагностику и статическую границу эффективности.
- [Роль ошибок округления на Ouro](https://arxiv.org/abs/2610.34436), [SinkLoop](https://arxiv.org/abs/2612.26528). Позиции в начале запроса и глубина ключей и значений уже изучались. Само влияние стартовой позиции на ответ нельзя заявлять как новый эффект.

### Новые проверки 26 декабря

- [Сторонняя проверка BT и ссылки на исходную реализацию Ouro](../thought_review/README.md)
- [Ближайшие методы проверки уверенности и цены размышления](../experiments/72.md)
- [Looped Latent Attention, сжатие памяти по виткам](https://arxiv.org/abs/2607.15456)
- [LoopDAS, повторное использование активаций между проходами](https://arxiv.org/abs/2612.15005)
- [Восстановление признаков при повторном применении блока](https://arxiv.org/abs/2612.21288)
- [Влияние топологии и ввода сигналов в повторный блок](https://arxiv.org/abs/2610.23036)
- [Поиск в разнородных векторных индексах HVMap](https://arxiv.org/abs/2611.01514)
- [ERA, миграция без полного перевычисления индекса](https://arxiv.org/abs/2611.26919)
- [PoTAS, совместимость результатов разных моделей](https://arxiv.org/abs/2611.39198)
- [Поиск новых общих опорных примеров из начального набора](https://arxiv.org/abs/2303.00721)

### Независимые попытки рассуждения и проверка на префиксах

- [Открытые трассы Ali Mohsin](https://huggingface.co/datasets/Ali-001-ch/earlystop-causal-forced-exit-audit/tree/49d42ba8592226b6cdf21843809303c04fe80b36). Фиксация контрольных сумм [здесь](../caucus/receipts.json).
- [FFS](https://arxiv.org/abs/2505.18149), [ранние голоса](https://arxiv.org/abs/2510.21067), [MARS](https://arxiv.org/abs/2606.12935), [прореживание](https://arxiv.org/abs/2508.03979).

- [Stable Answers, Unfinished Reasoning](https://arxiv.org/abs/2609.09989). Отрицательная проверка самосогласованности одной траектории.
- [Sequential Stopping Rules for LLM Reasoning](https://arxiv.org/abs/2612.04034). Различие между устойчивым большинством и верным ответом.
- [Cut Your Losses!](https://arxiv.org/abs/2604.16029). Отсечение малоперспективных параллельных траекторий.
- [ParaTempo](https://arxiv.org/abs/2608.16425). Уверенность в ответе в разные моменты и перераспределение работы.
- [Аудит ранней остановки](https://arxiv.org/abs/2611.00166).
- [StreamStop](https://arxiv.org/abs/2610.27981), [открытые последовательности действий](https://huggingface.co/datasets/jh2525/StreamStop).

### Бюджет проверок при спекулятивном декодировании

- Токены [Qwen3‑8B](https://huggingface.co/datasets/azeeer/eagle3-qwen3-8b-trajectories-v1/tree/93750ccc4ba1701c2ec6b75ca5e4c1a5d867daa6). Источник [Nemotron](https://huggingface.co/datasets/openeurollm/Nemotron-Post-Training-Dataset-v2-decontaminated). Авторские ссылки и лицензии отдельных записей в source_aliases оригинала. Публикуем только численные итоги.
- [SuffixDecoding](https://arxiv.org/abs/2411.04975), [SAM Decoding](https://arxiv.org/abs/2411.10666), [свежее и раннее совпадения](https://arxiv.org/abs/2611.19455).
- [Not-a-Bandit](https://arxiv.org/abs/2510.20064), [BanditSpec](https://arxiv.org/abs/2505.15141), [OnlineSPEC](https://arxiv.org/abs/2603.12617), [MetaSD](https://arxiv.org/abs/2604.05417).
- [Zero Entropy](https://arxiv.org/abs/2612.25280), [изменения жадной генерации при округлении](https://arxiv.org/abs/2611.27554).
- [Общая память блоков](https://arxiv.org/abs/2612.41143), [SinkLoop](https://arxiv.org/abs/2612.26528), [LoopDelta](https://arxiv.org/abs/2612.21564), [Marlin](https://arxiv.org/abs/2612.39723), [FREE](https://arxiv.org/abs/2310.05424).


### Сопоставление гарантий при спекулятивном декодировании

- [GOOSE, §4, Proposition 4](https://arxiv.org/html/2604.02047v1). Сохранение пути на общей стартовой позиции и гарантия ожидаемой длины шага. Прямой предшественник идеи добавить узлы к старому черновику. Для счёта на каждом префиксе при разных начальных позициях нужен дополнительный аргумент.
- [Sequoia](https://arxiv.org/abs/2402.12374) и [OPT-Tree](https://arxiv.org/abs/2406.17276). Оптимизация ожидаемой длины принятия и затрат на устройство. Здесь отдельно решается задача о наихудшей цене закрытия уже выбранного дерева.
- [Coupling without Communication and Drafter-Invariant Speculative Decoding](https://arxiv.org/abs/2408.07978). Способы получить одну ленту токенов при разных черновиках для стохастической выдачи. Зафиксированная реализация BY использует жадный поиск.
- [Speculative Ensemble](https://arxiv.org/abs/2502.01662), чередование двух моделей. [TableTune](https://arxiv.org/abs/2610.38968), настройка длины по измерениям. [SpecSched](https://arxiv.org/abs/2612.19820), распределение бюджета между узлами рабочего процесса. [READER](https://arxiv.org/abs/2508.09072), соединение поиска и модели черновика.


### Сравнение границ при расширении и повторном использовании черновика

- [Packed-SS, Assumption 3.1 и Lemma B.1](https://arxiv.org/html/2610.33379v1). Уже выводит монотонность достигнутой длины при сохранении верных предсказаний на последующих контекстах. Не приписывать себе это достаточное условие. Здесь проверяется, как сильно сбой монотонности влияет на прогресс при вложенных черновиках, и как обойтись без этого условия.
- [How Far Can Draft Trees Go?](https://arxiv.org/abs/2612.18604). Оракул пропускной способности на текущей позиции с учётом времени. Сравнить с оптимальной последовательностью будущих границ по числу проверок.
- [Исходный алгоритм поиска совпадений](https://github.com/apoorvumang/prompt-lookup-decoding). [Transformers v4.57.6, PromptLookupCandidateGenerator](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/candidate_generator.py#L1004-L1151) и [декодирование](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/generation/utils.py#L3513-L3655).
- [SmolLM2‑135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), [Qwen2.5‑0.5B‑Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775), [Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/tree/ea3f2471cf1b1f0db85067f1ef93848e38e88c25). [Маленькая Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) имеет тот же SHA256 файла tokenizer.json, что и [вариант на 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218).

- [vLLM v0.13.0, NgramProposer](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/v1/spec_decode/ngram_proposer.py#L255-L291) берёт раннее совпадение. В [варианте на GPU](https://github.com/vllm-project/vllm/blob/dec5d4727d327bc84daf1327de4417b1e27ddc59/vllm/v1/worker/gpu/spec_decode/ngram/speculator.py#L65-L148) из другого снимка кода при ничьей приоритет отдаётся правой позиции. Разобраны исходные тексты. Измерения времени CB относятся только к Hugging Face Transformers. Правила дополнения неполных предложений и порядок вызовов в других движках могут отличаться.

- [Qwen3‑235B‑A22B‑Instruct‑2507, открытые ответы по коду](https://huggingface.co/datasets/inference-optimization/dflash-code-multilingual-teacher-responses-qwen235b/tree/12c36a26afc2d65985096a702122e02e93361766), [H4, жадная генерация нескольких моделей на общих заданиях](https://huggingface.co/datasets/HuggingFaceH4/instruction-pilot-outputs-greedy/tree/ed57db6f9caafce2d4708a19bd6c6d0e6e7980eb). Для CE тексты повторно разбиваются на токены. [Qwen2.5‑1.5B‑Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306), [Qwen3‑4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c), [SmolLM2‑1.7B‑Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674).


### Сходимость вычислений на разных процессорах и попарное насыщение

- [Документация ONNX Runtime о насыщении VPMADDUBSW](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) и [реализация замены S8 на U8 в 1.24.4](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/optimizer/qdq_transformer/avx2_weight_s8_to_u8.cc). Известные варианты сравнения — уменьшение диапазона или U8. [Путь матричного умножения MLAS](https://github.com/microsoft/onnxruntime/blob/v1.24.4/onnxruntime/core/mlas/lib/qgemm_kernel_avx2.cpp).
- [PQS](https://arxiv.org/html/2504.09064v1), §3.2 и обсуждение Software Scheduling. Сортирует частичные произведения после чтения активаций. [A2Q](https://arxiv.org/abs/2308.13504), [A2Q+](https://arxiv.org/abs/2401.10432), [AXE](https://arxiv.org/abs/2409.17092) рассматривают ограничения при квантовании с заданным накопителем. Проверяем независимую от входа перепаковку по матрице опубликованного чекпойнта.
- [INT8 Quantization Makes ARM Edge Inference Dispatch-Invariant](https://arxiv.org/abs/2607.23227) подробно разбирает, как PMADDUBSW нарушает переносимость на x86. [The Integer Alibi](https://arxiv.org/abs/2608.13756) отделяет накопление без переполнения от последующего округления в GPU-ядрах. [Tritify](https://arxiv.org/abs/2611.13730) рассматривает сквозную воспроизводимость целочисленного инференса.
- [Файлы MiniLM2](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/tree/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/onnx), [GLUE RTE](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/rte).
 
### Общие случайные числа, список догадок и оптимальные деревья

- [Bavarian et al., Optimality of Correlated Sampling Strategies](https://arxiv.org/abs/1612.01041). Острый минимакс для одной догадки. [Daliri et al.](https://arxiv.org/abs/2408.07978) рассматривают общую случайность для воспроизводимой генерации.
- [Kobus и Gündüz, Speculative Sampling via Exponential Races, Findings ACL 2025](https://aclanthology.org/2025.findings-acl.936/). Ближайший предшественник. Алгоритм 5 уже использует общий набор экспонент, первое событие p и первые различные события q. Алгоритм 3 и (2) строят дерево по произведениям. Лемма C.1 касается первого прихода. [Sequoia](https://arxiv.org/abs/2402.12374) §3.1 и [Pankratov и Alistarh](https://arxiv.org/abs/2512.11718) лемма 1 также оптимизируют размещение узлов.
- [Poisson matching](https://arxiv.org/abs/1812.03616), [Gumbel list sampling](https://arxiv.org/abs/2506.05632), [MPFR](https://arxiv.org/abs/2609.21858), в особенности теорема B.1, формула (13). Геометрический хвост для независимых предложений. В CK исследована точная минимаксная зависимость от TV для списков без требования независимости.
- [Pando](https://arxiv.org/abs/2611.32269), §3.3, смешивание вероятностей q и softmax после добавления общего шума. [STAND](https://arxiv.org/abs/2506.04708), [RECAP](https://arxiv.org/abs/2611.05894), [Token Recycling](https://arxiv.org/abs/2408.08696). Разные способы построить дешёвый черновик с повторным использованием информации. Перенос формулы Pando на наш словарь не воспроизводит полную систему.


### Сбой арифметики и причинность динамических шкал

- [Коррекция смещения при квантизации без данных, Nagel et al., 2019](https://arxiv.org/abs/1906.04721). Важный предшественник для CV. Там исправляют среднюю ошибку от округления коэффициентов. Здесь смещение B(z) точно вычисляется для нулевого сигнала при уже выбранных целых коэффициентах.
- [BERT Busters](https://arxiv.org/abs/2105.06990) и [частотный эффект аномальных измерений](https://arxiv.org/abs/2205.11380) о небольшом числе каналов LayerNorm, [Bondarenko et al.](https://arxiv.org/abs/2109.12948) о структурированных выбросах в трансформерах. Особая роль отдельных координат известна. [Измерение диспетчеризации на ARM](https://arxiv.org/abs/2607.23227) показывает, что на другой архитектуре квантизация может, напротив, стабилизировать вычисления.
- [NLI MiniLM](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768), [MNLI](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli), [версии моделей и наборов для остальных задач](../factcheck/multi_files.json). Номера классов MiniLM 0, 1, 2 означают противоречие, следование и нейтральность. У исходного GLUE MNLI другой порядок. [Сверка](../intsafe/mediate_eval.py).
- [A Masked Future Is Not a Hidden Future](https://arxiv.org/abs/2611.36044). Прямая связь будущего с предыдущими предсказаниями через общую шкалу уже показана для MXFP8 внимания, предложена локальная шкала. [Артефакты квантизации при оценке надёжности](https://arxiv.org/abs/2611.32848) затрагивают зависимость от соседей. [Условность точного воспроизведения](https://arxiv.org/abs/2606.15621), [проверка быстрых систем инференса](https://arxiv.org/abs/2611.29663) и [LLM-42](https://arxiv.org/abs/2601.17768) показывают необходимость контроля формы вычислений и состояния кэша.
- [Параллельное декодирование как решение системы уравнений](https://arxiv.org/abs/2305.10427) и [CLLM](https://arxiv.org/abs/2403.00835) об итерациях Якоби. Ограничение треугольности проверяется здесь в реальных графах генерации. [Точные файлы языковых моделей и выборки LAMBADA](../intsafe/decoder_files.json), [описание DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html), [MatMulInteger](https://onnx.ai/onnx/operators/onnx__MatMulInteger.html).


### Жадное декодирование, траектории и детерминизм

- [When Fixed Width Is Not Enough, v4, 12 декабря 2026](https://doi.org/10.5281/zenodo.24787384), [с. 16](https://zenodo.org/records/24787384/files/when-fixed-width-is-not-enough-v4.pdf#page=16). Прямой предшественник DB, DD и DE. Два отвергнутых предложения могут сохранить в принятой записи разный бит. Автор предлагает проверять это подстановкой другого хвоста. Смена прошлых длин принятия разыгрывается в эксперименте. Изучаем конкретную реализацию на INT8 и измеряем реальное число разных вариантов будущего при фиксированных длинах. [Сравнение и отдельная проверка](../indexbridge/review_ghost.md).
- [SamePath](https://arxiv.org/abs/2612.11575) о сохранении порядка вычислений вплоть до GPU разных производителей. [BlockLock](https://arxiv.org/abs/2611.06977) о защите формы вычисления при совместной обработке запросов. [Exact on Paper](https://arxiv.org/abs/2611.29663) включает смену ответов из-за планировщика, даже если итоговая доля ответов почти не меняется. Отличия проверок CZ и DB видны уже при одной и той же форме, одиночном запросе и фиксированном начальном состоянии.
- [Jet-RL](https://arxiv.org/abs/2601.14243), [Sampler Replay](https://arxiv.org/abs/2611.41862), [Refresh or Reweight](https://arxiv.org/abs/2612.02058). Обсуждают несовпадение вероятностей и способы обучения. В DF специально изолирована смена длины вызова в одном и том же графе при неизменных параметрах. Это проверка оценок вероятности, без распространения градиента.
- [Содержимое проверяемых экспортов и SHA-256](../intsafe/decoder_files.json), [SmolLM2](https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX), [Qwen2.5](https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct), [SmolLM2‑360M](https://huggingface.co/onnx-community/SmolLM2-360M-Instruct-ONNX), [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4), [задачи и хеши DF](../intsafe/probability.py).

### Подсказки, расписания и правки

- [CalTree-LR](https://arxiv.org/abs/2612.31111), [DraftBridge](https://arxiv.org/abs/2612.23924), [EfficientEdit](https://arxiv.org/abs/2506.02780), [PLD+](https://arxiv.org/abs/2412.01447), [LoopFlash](https://arxiv.org/abs/2612.26350), [Speedbumps](https://arxiv.org/abs/2610.10929). Близкие направления с разными ограничениями и целями. В частности, провал одного шага при дополнительных подсказках и провал при *росте* числа принятых токенов в каждом отдельном состоянии — разные явления.
- [Проверка принятия в Transformers 5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/generation/utils.py#L4154-L4169).
- [Littlestone и Warmuth, The Weighted Majority Algorithm, 1994](https://doi.org/10.1006/inco.1994.1009). Предшественник потенциальных оценок в экспериментах CQ и CR. Сравнение с оценками онлайн-обучения при неизвестном выравнивании собрано в [дополнении](../indexbridge/block_gap.md).


### Согласованность вероятностей

- [Stein и Mizzi, The harmonic consistency index for the analytic hierarchy process](https://doi.org/10.1016/j.ejor.2005.10.057). Связанный случай согласованности попарных отношений. Приведённые [критерии для строк вероятностей](../intsafe/normalization.md) требуют отдельного различения парного и общего условия.
- [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), [Chen et al., Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318). Случайные предложения и коррекция при едином целевом распределении. [DH](../experiments/113.md) проверяет исполнение предпосылки о едином распределении в численном графе.

## Выборка и независимость запросов

Проверенные варианты статей и место конкретного сравнения собраны в отдельных обзорах [отказа](../indexbridge/review_ghost.md), [выпуклых оболочек и целевых строк](../indexbridge/review_dh_refs.md) и [списков без связи](../indexbridge/review_minimax.md).

- [When Fixed Width Is Not Enough, v4](https://doi.org/10.5281/zenodo.25110345), 12 декабря 2026 года. Важна именно [с. 16 версии 4](https://zenodo.org/records/25110345/files/when-fixed-width-is-not-enough-v4.pdf#page=16) с примером одного бита и [с. 18](https://zenodo.org/records/25110345/files/when-fixed-width-is-not-enough-v4.pdf#page=18). Ранее записанный DOI семейства версий не фиксировал редакцию.
- [A Masked Future Is Not a Hidden Future](https://arxiv.org/abs/2611.36044). Общая шкала в MXFP8-внимании, закрытая маской будущая позиция меняет округление прошлых значений. [Спецификация DynamicQuantizeLinear](https://onnx.ai/onnx/operators/onnx__DynamicQuantizeLinear.html) задаёт скалярную шкалу по всему входу. [LLM.int8()](https://arxiv.org/abs/2208.07339) показывает более раннее применение повекторной нормировки.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) и [SamePath](https://arxiv.org/abs/2612.11575). Общая задача воспроизводимости при изменении группировки и оборудования. DL–DN меняют состав строк при одинаковой форме входов.
- [When Candidate-Dependent Proxies Preserve Exact Speculative Sampling](https://doi.org/10.5281/zenodo.23309889). В работе меняется прокси, в DH–DI меняется закон целевой проверки. [Aczél и Wagner](https://doi.org/10.1137/0601029) о линейном объединении прогнозов.
- [Bavarian и соавторы](https://arxiv.org/abs/1612.01041), [Daliri и соавторы](https://arxiv.org/abs/2408.07978), [Kobus и Gündüz](https://aclanthology.org/2025.findings-acl.936/), [Liu и соавторы](https://arxiv.org/abs/2609.21858). Согласование без коммуникации, экспоненциальная гонка и геометрический хвост для пуассоновского списка. Вклад исследования отделён в [теореме о гарантии списка](../guard/minimax.md).
- [PQS](https://arxiv.org/abs/2504.09064). Родственная перестановка слагаемых для уменьшения переполнений. [Критерий безопасной пары](../intsafe/proof.md) использует только веса.
- [SinkLoop](https://arxiv.org/abs/2612.26528). Повторное использование состояния и выделенная начальная позиция в моделях с повторными проходами. [Разбор](../literature/bo.md).
- [Модели и контрольные суммы](../intsafe/decoder_files.json), [закреплённые версии заданий DF/DJ](../intsafe/probability.py), [CanItEdit](https://huggingface.co/datasets/nuprl/CanItEdit/tree/3c07f38b1f9385f3214fcea94d4664c79df0d36a), [матрица программных версий](../intsafe/requirements.txt).

### Неизменяемые точки истории ветки

[Протоколы до создания независимых выборок](https://github.com/shalmanau/ai-research/commits/research/predecode-reading/predecode/experiments) видны в истории. Для проверки хронологии можно открыть конкретные снимки.

- [DC](https://github.com/shalmanau/ai-research/blob/331d89099b6bb7fecb4b564f8b56c013047b8562/predecode/experiments/108.md) · [DF](https://github.com/shalmanau/ai-research/blob/c7388ec07e9d85f9c5b23527aa3c97df1e264c69/predecode/experiments/111.md) · [DH](https://github.com/shalmanau/ai-research/blob/631c9262ed8dddff7a4db78207853d952505c636/predecode/experiments/113.md) · [DI](https://github.com/shalmanau/ai-research/blob/f6d74c698b5a3e5310b37443d06ac94219f424a6/predecode/experiments/114.md) · [DJ](https://github.com/shalmanau/ai-research/blob/2aa5021967a1968fd0aef96628408d8da4cdd9dd/predecode/experiments/115.md)
- [DK с поправкой размера до расчёта](https://github.com/shalmanau/ai-research/blob/3b41e16049daf22713dd46d195193458a205424a/predecode/experiments/116.md) · [DL](https://github.com/shalmanau/ai-research/blob/14738054ad6a37e7a919dce69ef4f86b42c716cf/predecode/experiments/117.md) · [DL Qwen](https://github.com/shalmanau/ai-research/blob/9a9090bdd042c8afb73fc4f2f51c1fd142838f51/predecode/experiments/117.md) · [DM](https://github.com/shalmanau/ai-research/blob/03e477e87cd0c5302c75bca134cd251d5754b67b/predecode/experiments/118.md) · [DN](https://github.com/shalmanau/ai-research/blob/b0dc6831a10d232759b2a5b014e2829a8fb26285/predecode/experiments/119.md)

- [DO до запуска](https://github.com/shalmanau/ai-research/blob/8f485ec41bdb96e96bb81f568a2c47b8ff89399e/predecode/experiments/120.md) · [ARC-Easy train](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Easy)
