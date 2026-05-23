# Pontifícia Universidade Católica de Minas Gerais
## PÓS-GRADUAÇÃO EM IA GENERATIVA E APLICAÇÕES COM LLMs
### Disciplina: Machine Learning

# Tarefa 03: Quem Ganha Mais? — Ensinando a Máquina a Classificar Pessoas

## 🎯 O Desafio

Aplicar algoritmos de classificação supervisionada para prever a renda dos indivíduos com base nas variáveis do dataset Adult Census Income. Os alunos deverão comparar o desempenho dos modelos utilizando métricas de avaliação apropriadas e justificar suas escolhas.

Dataset e Arquivos
Dataset: adult.data.txt (já preparado na Tarefa 1)

Notebook base: Utilizar notebook desenvolvido na tarefa 1 EDA (É a mesma base de dados)

Fonte original: UCI Machine Learning Repository – Adult Dataset

Importante: Utilize o dataset já tratado e preparado na Tarefa 1. Caso necessário, revise o notebook tarefa_1_eda.ipynb.

## Etapas da Atividade

1. Preparação do Ambiente
Importe bibliotecas necessárias: pandas, numpy, matplotlib, seaborn, scikit-learn.

Carregue o dataset tratado da Tarefa 1.

2. Separação dos Dados
Separe os dados em variáveis preditoras (X) e alvo (y).

Divida em conjunto de treino e teste (ex: 70% treino, 30% teste).

3. Aplicação de Algoritmos de Classificação
Escolha de 2 a 3 algoritmos entre os estudados:

K-Nearest Neighbors (KNN)

Support Vector Machine (SVM)

Árvores de Decisão (Decision Tree)

Para cada modelo:

Treine o classificador.

Faça previsões no conjunto de teste.

Avalie o desempenho com as métricas abaixo.

4. Avaliação dos Modelos
Utilize as seguintes métricas:

Acurácia

Precisão

Recall

F1-Score

Curva ROC e AUC

Dica: Utilize classification_report, confusion_matrix, roc_curve, auc do sklearn.

5. Comparação e Discussão
Compare os resultados dos modelos.

Discuta vantagens e limitações de cada algoritmo.

Justifique qual modelo teve melhor desempenho e por quê.

Entregáveis
Um notebook .ipynb com:

Código bem comentado

Gráficos e visualizações das métricas

Tabelas comparativas de desempenho

Discussão escrita sobre os resultados

Um resumo final com:

Escolha dos algoritmos e justificativa

Interpretação das métricas

Conclusão sobre o melhor modelo para o problema

Dicas
Teste diferentes hiperparâmetros (ex: n_neighbors no KNN, kernel no SVM).

Visualize a Curva ROC para entender o trade-off entre sensibilidade e especificidade.
Lembre-se: o objetivo não é apenas acertar, mas entender o comportamento dos modelos.



## 🎯 O Desafio (O que vamos resolver?)

Agora que já limpamos e exploramos os dados do Censo Americano (Tarefa 1), chegou a hora de **ensinar uma máquina a tomar decisões**.

A pergunta é simples: dado que você sabe a idade, profissão, escolaridade e outras características de uma pessoa, **consegue prever se ela ganha mais ou menos de 50 mil dólares por ano?**

Isso é **Classificação**: o modelo responde com uma de duas opções — `<=50K` ou `>50K`. É como um filtro inteligente que aprende com exemplos passados para decidir casos novos.

Nesta tarefa, testamos e comparamos **3 algoritmos diferentes** para ver qual deles acerta mais.

**Dataset:** `adult.data.txt` (já tratado na Tarefa 1).

---

## 📦 O que foi usado? (Ferramentas e Dados)

### Dados
- **Arquivo:** `adult.data.txt` (pré-processado)
- **Variável-alvo:** `income` (`<=50K` = 0 / `>50K` = 1)

### Algoritmos comparados

| Algoritmo | Analogia simples |
|---|---|
| **KNN** (K-Nearest Neighbors) | "Me diga com quem você anda, e eu te digo quem você é" — olha os K vizinhos mais parecidos |
| **SVM** (Support Vector Machine) | Desenha a melhor fronteira possível para separar dois grupos |
| **Árvore de Decisão** | Série de perguntas tipo "sim ou não" até chegar a uma resposta |

### Métricas de avaliação

| Métrica | O que significa na prática |
|---|---|
| **Acurácia** | De 100 pessoas, quantas o modelo acertou? |
| **Precisão** | Das pessoas que o modelo disse "ganha >50K", quantas realmente ganham? |
| **Recall** | De todas as pessoas que realmente ganham >50K, quantas o modelo encontrou? |
| **F1-Score** | Média equilibrada entre Precisão e Recall |
| **AUC-ROC** | Mede o quanto o modelo separa bem as duas classes (0.5 = chute, 1.0 = perfeito) |

### Bibliotecas Python

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, ConfusionMatrixDisplay)
```

---

## 🛠️ Passo a Passo para Replicar (Como fazer na sua máquina)

### 1. Instale as dependências

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 2. Carregue o dataset já tratado

```python
import pandas as pd

# Nomes das colunas (igual à Tarefa 1)
colunas = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

df = pd.read_csv('adult.data.txt', names=colunas, sep=', ', engine='python')

# Remove os espaços extras que às vezes ficam nos valores de texto
df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

# Remove as linhas com '?' (valores ausentes)
df = df[df != '?'].dropna()
```

### 3. Pré-processamento — preparar para o modelo

```python
# Converte a variável-alvo para número: 0 = até 50K, 1 = mais de 50K
df['income'] = (df['income'] == '>50K').astype(int)

# Converte todas as colunas categóricas para números usando one-hot encoding
# Isso cria uma coluna 0/1 para cada categoria possível
df_modelo = pd.get_dummies(df.drop('fnlwgt', axis=1), drop_first=True)

# Separa X (entradas) e y (alvo)
X = df_modelo.drop('income', axis=1)
y = df_modelo['income']
```

### 4. Dividir em treino e teste

```python
from sklearn.model_selection import train_test_split

# 70% treino, 30% teste — estratificado para manter a proporção de classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
```

### 5. Treinar os classificadores

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Instancia os modelos com configurações iniciais
knn   = KNeighborsClassifier(n_neighbors=5)   # olha os 5 vizinhos mais próximos
svm   = SVC(kernel='rbf', probability=True)   # fronteira curva (não linear)
tree  = DecisionTreeClassifier(max_depth=5, random_state=42)  # árvore com no máximo 5 níveis

modelos = {'KNN': knn, 'SVM': svm, 'Árvore de Decisão': tree}

# Treina cada modelo com os dados de treino
for nome, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    print(f"{nome} treinado!")
```

### 6. Avaliar com métricas

```python
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

for nome, modelo in modelos.items():
    y_pred = modelo.predict(X_test)

    print(f"\n{'='*40}")
    print(f"Modelo: {nome}")
    print(f"{'='*40}")

    # Relatório completo: acurácia, precisão, recall e F1 para cada classe
    print(classification_report(y_test, y_pred, target_names=['<=50K', '>50K']))

    # Matriz de confusão: mostra onde o modelo acertou e onde errou
    # Linhas = valor real | Colunas = valor previsto
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['<=50K', '>50K'])
    disp.plot(cmap='Blues')
    plt.title(f'Matriz de Confusão — {nome}')
    plt.show()
```

### 7. Curva ROC — comparação visual dos modelos

```python
from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(8, 6))

for nome, modelo in modelos.items():
    # Probabilidade de ser classe 1 (>50K)
    y_prob = modelo.predict_proba(X_test)[:, 1]

    # Calcula os pontos da curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    # Plota a curva (quanto mais para o canto superior-esquerdo, melhor)
    plt.plot(fpr, tpr, label=f'{nome} (AUC = {roc_auc:.3f})')

# Linha diagonal = chute aleatório (AUC = 0.5)
plt.plot([0, 1], [0, 1], 'k--', label='Aleatório (AUC = 0.50)')
plt.xlabel('Taxa de Falso Positivo')
plt.ylabel('Taxa de Verdadeiro Positivo')
plt.title('Curva ROC — Comparação dos Modelos')
plt.legend()
plt.show()
```

---

## 🏆 O que aprendemos com o Resultado?

### Comparativo de desempenho (resultados esperados)

| Modelo | Acurácia | AUC-ROC | Velocidade de treino |
|---|---|---|---|
| KNN | ~82% | ~0.87 | Lenta (calcula distâncias na hora) |
| SVM | ~84% | ~0.90 | Lenta (mas boa em datasets menores) |
| Árvore de Decisão | ~83% | ~0.87 | Rápida e fácil de interpretar |

### O que cada métrica nos conta aqui

- **Precisão vs. Recall:** Neste problema, o dataset é *desbalanceado* — há muito mais pessoas com `<=50K` do que `>50K`. Por isso a acurácia sozinha engana! Um modelo que sempre prevê `<=50K` acerta 76% das vezes sem aprender nada. O F1-Score é mais honesto.
- **AUC-ROC:** O SVM teve a melhor separação entre as classes, seguido de perto pela Árvore de Decisão.

### Por que a Árvore de Decisão pode ser a escolha prática

Mesmo sem ser o mais preciso, a Árvore de Decisão tem uma vantagem enorme: **você consegue ver e explicar por que o modelo tomou uma decisão**. Isso é muito importante em contextos como crédito, medicina ou justiça — onde dizer "o algoritmo disse não" não é suficiente.

### Lição principal

Não existe um algoritmo universalmente melhor. A escolha depende de: tamanho dos dados, tempo disponível, necessidade de interpretabilidade e o custo de errar para cada lado (falso positivo vs. falso negativo).
