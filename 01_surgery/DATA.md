# Источник данных

E. Alpaydin и C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

В файле `uci_train.npz` под ключом `data` хранится полный `optdigits.tra` из [архива UCI](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip). Изменён только формат хранения, CSV преобразован в массив 3823 × 65 целых чисел `uint8` и сжат без потерь. Последний столбец содержит метку. SHA256 исходного файла равен `e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd`. Идентичность всех строк `optdigits.tes` данным `sklearn.datasets.load_digits` проверена при подготовке. Отдельная загрузка для экспериментов не нужна.

В официальном разбиении 30 человек написали цифры для обучающей части, другие 13 для тестовой. Первичный пилот использует только вторую часть и случайное разбиение по изображениям, так что один почерк может встречаться и при обучении, и при тестировании. Дополнительные эксперименты используют официальное разбиение. В них изображения 13 человек уже участвовали в первом пилоте. Это проверка переноса между авторами внутри каждой серии обучения, а не новый независимый набор для окончательной проверки гипотез.

Для самостоятельной конвертации из архива запустите в папке работы следующий код.

```python
import io, hashlib, zipfile, urllib.request
from sklearn.datasets import load_digits
import numpy as np

url = 'https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip'
archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
raw = archive.read('optdigits.tra')
assert hashlib.sha256(raw).hexdigest() == 'e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd'
np.savez_compressed('uci_train.npz', data=np.loadtxt(io.BytesIO(raw), delimiter=',', dtype=np.uint8))
test = np.loadtxt(archive.open('optdigits.tes'), delimiter=',', dtype=np.uint8)
x, y = load_digits(return_X_y=True)
assert np.array_equal(test, np.c_[x,y])
```
