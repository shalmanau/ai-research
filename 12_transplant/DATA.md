# Изображения для повтора

- MNIST, Yann LeCun, Corinna Cortes и Christopher Burges. [Описание и происхождение](https://www.tensorflow.org/datasets/catalog/mnist), [статья о распознавании рукописных цифр](https://doi.org/10.1109/5.726791). Исходные файлы IDX взяты из публичного зеркала [OSSci](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz).
- Fashion-MNIST, Han Xiao, Kashif Rasul, Roland Vollgraf, Zalando Research. [Статья](https://arxiv.org/abs/1708.07747), [репозиторий](https://github.com/zalandoresearch/fashion-mnist), [лицензия](FASHION-LICENSE.txt).

В каждой базе 60 000 обучающих и 10 000 тестовых картинок. Порядок и разбиение сохранены. Включённые файлы mnist_14.npz и fashion_14.npz содержат суммы четырёх целых яркостей в каждом непересекающемся квадрате 2×2, в порядке строк. После деления на 1020 получаем 196 входов от нуля до единицы. Внутренние имена массивов — train_sum, test_sum, train_label, test_label. Совпадение распакованных значений и исходной процедуры усреднения проверено для всех изображений.

Для пересборки из сети в этой папке выполнить `python data.py`. Файлы загружаются в cache, содержимое сверяется по SHA-256. В обычном режиме запуска архивы уже доступны локально.
