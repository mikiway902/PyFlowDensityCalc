# Приведённая плотность потока массы газа

На одной сетке приведённых скоростей $\lambda$ вычисляю газодинамическую функцию $q(\lambda)$ при разных показателях адиабаты $k$. Каждая строка тензора соответствует одному значению $k$, каждый столбец — значению $\lambda$.

[Открыть в Colab](https://colab.research.google.com/github/mikiway902/PyFlowDensityCalc/blob/main/main.ipynb) · [Ноутбук](main.ipynb) · [Скрипт на Python](MainCode.py) · [Таблица Excel](Results/results.xlsx)

![Семейство кривых приведённой плотности потока массы](Results/plot.png)

## Расчёт

$$
q(\lambda)=\lambda\left(\frac{k+1}{2}\right)^{\frac{1}{k-1}}
\left(1-\frac{k-1}{k+1}\lambda^2\right)^{\frac{1}{k-1}}
$$

Для проверки нормировки можно подставить $\lambda=1$ — все кривые проходят через точку $q=1$. Для каждого $k>1$ физическая ветвь ограничена диапазоном $0\leq\lambda\leq\sqrt{(k+1)/(k-1)}$.

PyTorch выполняет вычисления над всей сеткой на CPU или, при наличии CUDA, на GPU. Скрипт маскирует хвост строки начиная с первого значения $q\leq 10^{-4}$. При анализе выгрузки учитывайте физическую границу отдельно для каждого $k$.

## Запуск

```bash
python -m pip install -r requirements.txt
python MainCode.py
```

Введите `0` для стандартной сетки или `1` для ввода параметров. В стандартном режиме $k$ меняется от 1,05 до 1,75 с шагом 0,05, а $\lambda$ — от 0,01 до 4,00 с шагом 0,01.

## Выходные файлы

- [plot.png](Results/plot.png) — семейство кривых.
- [density.csv](Results/density.csv) и [lambda_var.csv](Results/lambda_var.csv) — матрицы значений функции и аргумента без заголовков.
- [results.xlsx](Results/results.xlsx) — те же данные на листах `density` и `lambda_var`. Экспорт выполняют pandas и openpyxl.
