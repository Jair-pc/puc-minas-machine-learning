# Pontifícia Universidade Católica de Minas Gerais
## PÓS-GRADUAÇÃO EM IA GENERATIVA E APLICAÇÕES COM LLMs
### Disciplina: Machine Learning

# Tarefa 04: Vale a Pena Ligar? — Prevendo Quem Vai Aderir ao Produto do Banco


## 🎯 O Desafio

Desenvolver um projeto de classificação utilizando uma das bases de dados disponíveis no portal do aluno. O aluno deverá aplicar de um a dois algoritmos supervisionados entre os seguintes:

Regressão Logística

Naive Bayes

Redes Neurais

O foco é construir modelos preditivos, avaliar seu desempenho e interpretar os resultados com base nas variáveis disponíveis.

Bases de Dados Disponíveis
O aluno deverá escolher uma das bases abaixo:

Nome da Base	Descrição
Bank Marketing	Dados de campanhas de marketing de um banco.
dados_risco_credito.csv	Dados simulados sobre risco de crédito de clientes.
Ambas estão disponíveis no Portal do Aluno. A base "Bank Marketing" também pode ser consultada neste linkLinks to an external site.

## Etapas da Tarefa

1. Definição do Problema

Identificar o tipo de problema (classificação)
Definir métricas de sucesso
Estabelecer objetivos claros e mensuráveis
2. Coleta e Preparação dos Dados

Coleta de dados relevantes
Verificação da qualidade dos dados
Identificação de dados faltantes e duplicatas
Análise preliminar da integridade dos dados
3. Análise Exploratória de Dados (EDA)

Análise estatística descritiva
Visualização de dados
Identificação de padrões e outliers
4. Pré-processamento dos Dados
Tratamento efetivo de dados faltantes (imputação)
Normalização/Padronização (se necessário)
Divisão em treino/teste
Preparação final para modelagem
5. Seleção e Treinamento do Modelo

Escolha de algoritmos apropriados
Treinamento / Ajuste de hiperparâmetro
6. Avaliação do Modelo

Aplicação de métricas de avaliação
Análise de performance
Validação em dados de teste
Análise de erros
Entregáveis
O aluno deverá entregar um notebook .ipynb contendo:

Código comentado

Visualizações e gráficos

Análises escritas e interpretações

Nome completo no início do notebook

Data de entrega: até 15/12/2025

Dicas
Utilize bibliotecas como scikit-learn, matplotlib, seaborn, pandas, numpy.

Para Redes Neurais, pode usar MLPClassifier do sklearn ou Keras/TensorFlow (opcional).

Justifique suas escolhas com base nos dados e nos resultados obtidos.


## 🎯 O Desafio (O que vamos resolver?)

Imagine que você trabalha num banco e precisa ligar para clientes oferecendo um depósito a prazo. Mas ligar para todo mundo é caro e incomoda as pessoas. Como decidir **quem tem mais chance de dizer "sim"?**

Ou então: você analisa pedidos de crédito e precisa decidir se uma pessoa é um **bom ou mau pagador** antes de emprestar dinheiro. Errar para o lado errado custa muito caro!

Isso é um problema de **Classificação Binária**: o modelo aprende com dados históricos e, para cada novo cliente, responde: vai aderir? (sim/não) — ou vai pagar? (bom/mau risco).

Nesta tarefa usamos três algoritmos diferentes de uma família chamada **"Aprendizado Supervisionado"**:

- **Regressão Logística** — simples e rápida, como um termômetro de probabilidade
- **Naive Bayes** — usa estatística probabilística, como um detetive de padrões
- **Redes Neurais** — imita (de forma simplificada) como o cérebro humano aprende

---

## 📦 O que foi usado? (Ferramentas e Dados)

### Opções de dataset (escolha uma)

**Opção A — Bank Marketing**
- **Arquivo:** `bank.csv` ou `bank-full.csv`
- **Fonte:** [UCI — Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- **Tamanho:** ~45 mil clientes, 17 colunas
- **Variável-alvo:** `y` — o cliente subscreveu o depósito? (`yes`/`no`)

**Opção B — Risco de Crédito**
- **Arquivo:** `dados_risco_credito.csv`
- **Fonte:** Portal do Aluno
- **Variável-alvo:** coluna de risco (`bom`/`mau`)

### Algoritmos usados

| Modelo | Analogia | Quando usar |
|---|---|---|
| Regressão Logística | Curva em "S" que converte score em probabilidade | Dados lineares, precisa de interpretabilidade |
| Naive Bayes | Calcula probabilidades independentes para cada variável | Dados de texto, dados esparsos |
| MLP (Rede Neural) | Neurônios artificiais em camadas que aprendem padrões complexos | Quando há muitas interações entre variáveis |

### Bibliotecas Python

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
```

---

## 🛠️ Passo a Passo para Replicar (Como fazer na sua máquina)

### 1. Instale as dependências

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 2. Carregue e entenda os dados

```python
import pandas as pd

# Carrega o dataset (atenção: o Bank Marketing usa ';' como separador, não ','!)
df = pd.read_csv('bank.csv', sep=';')

# Visão geral do dataset
print(df.shape)        # quantas linhas e colunas
df.head()              # primeiras linhas
df.info()              # tipos de dados
df.describe()          # estatísticas das colunas numéricas

# Verifica o desbalanceamento da variável-alvo
# (esperado: muito mais 'no' do que 'yes')
df['y'].value_counts(normalize=True) * 100
```

### 3. Análise exploratória rápida

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Gráfico de barras: distribuição da variável-alvo
df['y'].value_counts().plot(kind='bar', color=['coral', 'steelblue'])
plt.title('Distribuição da variável-alvo (aderiu ao depósito?)')
plt.xlabel('Resposta')
plt.ylabel('Quantidade')
plt.xticks(rotation=0)
plt.show()

# Taxa de adesão por faixa etária
# groupby agrupa os dados por job e calcula a proporção de 'yes'
taxa_por_job = df.groupby('job')['y'].apply(
    lambda x: (x == 'yes').mean() * 100
).sort_values(ascending=False)

taxa_por_job.plot(kind='bar', color='teal')
plt.title('Taxa de adesão por profissão (%)')
plt.ylabel('% que disse "yes"')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

### 4. Pré-processamento

```python
from sklearn.preprocessing import LabelEncoder, StandardScaler

df_proc = df.copy()

# Converte a variável-alvo para 0/1
df_proc['y'] = (df_proc['y'] == 'yes').astype(int)

# Identifica as colunas categóricas (tipo 'object' = texto)
colunas_categoricas = df_proc.select_dtypes(include='object').columns.tolist()

# Aplica Label Encoding (converte texto para números sequenciais)
le = LabelEncoder()
for col in colunas_categoricas:
    df_proc[col] = le.fit_transform(df_proc[col])

# Separa X e y
X = df_proc.drop('y', axis=1)
y = df_proc['y']

# Normaliza as variáveis numéricas (importante para Redes Neurais e Regressão Logística)
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
```

### 5. Dividir treino e teste

```python
from sklearn.model_selection import train_test_split

# 80% treino, 20% teste; stratify mantém a proporção de classes
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
```

### 6. Treinar os três modelos

```python
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# Regressão Logística: simples, rápida, boa baseline
lr = LogisticRegression(max_iter=1000, random_state=42)

# Naive Bayes: probabilístico, assume independência entre variáveis
nb = GaussianNB()

# Rede Neural com 2 camadas ocultas (100 e 50 neurônios)
# max_iter=300 = número máximo de épocas de treinamento
mlp = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, random_state=42)

modelos = {
    'Regressão Logística': lr,
    'Naive Bayes': nb,
    'Rede Neural (MLP)': mlp
}

# Treina todos os modelos
for nome, modelo in modelos.items():
    modelo.fit(X_train, y_train)
```

### 7. Avaliar e comparar

```python
from sklearn.metrics import classification_report, roc_auc_score

for nome, modelo in modelos.items():
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]

    print(f"\n{'='*45}")
    print(f"Modelo: {nome}")
    print(classification_report(y_test, y_pred, target_names=['Não', 'Sim']))
    print(f"AUC-ROC: {roc_auc_score(y_test, y_prob):.4f}")
```

---

## 🏆 O que aprendemos com o Resultado?

### Comparativo esperado de desempenho (Bank Marketing)

| Modelo | Acurácia (aprox.) | AUC-ROC (aprox.) | Ponto forte |
|---|---|---|---|
| Regressão Logística | ~90% | ~0.92 | Interpretável, rápida |
| Naive Bayes | ~84% | ~0.86 | Funciona com poucos dados |
| Rede Neural (MLP) | ~91% | ~0.93 | Captura padrões não-lineares |

### Atenção ao desbalanceamento

O dataset Bank Marketing tem ~88% de `"no"` e ~12% de `"yes"`. Isso significa que um modelo que **sempre diz não** acerta 88% das vezes — mas é completamente inútil! Por isso, sempre olhe o **F1-Score da classe minoritária** e o **AUC-ROC**, que são mais honestos.

### Insights de negócio

- Clientes contactados por **celular** tendem a aderir mais do que por telefone fixo.
- **Estudantes e aposentados** têm taxas de adesão acima da média.
- Clientes com **histórico de inadimplência** raramente aderem.

### Limitação principal

Os três algoritmos assumem que os dados de teste têm a mesma distribuição que os dados de treino. Em campanhas de marketing reais, o comportamento dos clientes muda com o tempo — o modelo precisaria ser re-treinado periodicamente.
