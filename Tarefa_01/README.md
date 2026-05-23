# Pontifícia Universidade Católica de Minas Gerais
## PÓS-GRADUAÇÃO EM IA GENERATIVA E APLICAÇÕES COM LLMs
### Disciplina: Machine Learning


# Tarefa 01: Detetive de Dados — Investigando o Censo Americano


## 🎯 O Desafio

Realizar uma análise exploratória completa e preparar o dataset Censo Adulto (Adult Census Income) para futuros modelos de Machine Learning. O foco é entender os dados, identificar padrões, tratar inconsistências e preparar as variáveis para modelagem.


## Etapas da Atividade

1. Importação e Visualização Inicial

Importe o dataset usando pandas.
Atribua nomes às colunas conforme o arquivo adult.names.
Visualize as primeiras linhas com head() e verifique o formato com info() e describe().

2. Análise Exploratória (EDA)
Realize uma análise detalhada com foco nas seguintes questões:

Tipos de variáveis
Quais são numéricas? Quais são categóricas?
Alguma variável precisa ser convertida?
Distribuições
Idade, horas trabalhadas por semana, educação, ocupação, etc.
Use histogramas, boxplots e gráficos de barras.
Valores ausentes ou inconsistentes
Identifique valores nulos ou marcadores como "?".
Quantifique e visualize com isnull() ou value_counts().
Relações com a variável alvo (income)
Quais variáveis parecem influenciar a renda?
Use groupby, crosstab, e gráficos comparativos.

3. Preparação dos Dados
Realize os seguintes passos:

Tratamento de valores ausentes
Decida entre remover ou imputar.
Normalização ou padronização (Opcional)
Aplique StandardScaler ou MinMaxScaler nas variáveis numéricas.
Criação de variáveis derivadas (Opcional)
Exemplo: agrupar faixas etárias, categorizar horas trabalhadas.
Entregáveis
Um notebook .ipynb com:

Código comentado
Gráficos e visualizações
Análises escritas (insights e decisões)
Um resumo final com:

Principais descobertas
Estratégias de preparação adotadas
Sugestões para modelagem futura


## 🎯 O Desafio (O que vamos resolver?)

Imagina que você recebe uma tabela enorme com informações de mais de 30 mil pessoas — idade, profissão, grau de estudo, horas de trabalho... E alguém te pergunta: **"quem ganha mais de 50 mil dólares por ano?"**

Antes de responder, você precisa entender os dados de perto. Eles estão bagunçados? Tem informação faltando? Existem padrões escondidos?

Isso é o que chamamos de **EDA (Exploratory Data Analysis)** — ou, em português, **Análise Exploratória de Dados**. É como ser um detetive: você examina as pistas (os dados) antes de tirar conclusões.

**Dataset usado:** Adult Census Income — dados reais do Censo dos EUA coletados pela UCI Machine Learning Repository.

**Pergunta-alvo:** Quais características de uma pessoa estão associadas a uma renda acima de 50 mil dólares/ano?

---

## 📦 O que foi usado? (Ferramentas e Dados)

### Dados
- **Arquivo:** `adult.data.txt`
- **Fonte:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult)
- **Tamanho:** ~32 mil linhas, 15 colunas
- **Variável-alvo:** `income` (`<=50K` ou `>50K`)

### Colunas principais

| Coluna | Tipo | O que representa |
|---|---|---|
| `age` | Numérica | Idade da pessoa |
| `education` | Categórica | Nível de escolaridade |
| `occupation` | Categórica | Profissão |
| `hours-per-week` | Numérica | Horas trabalhadas por semana |
| `income` | Categórica | Renda (alvo do modelo) |

### Bibliotecas Python

```python
import pandas as pd          # para manipular tabelas
import numpy as np           # para cálculos numéricos
import matplotlib.pyplot as plt  # para gráficos
import seaborn as sns        # para gráficos mais bonitos
from sklearn.preprocessing import StandardScaler  # para normalizar dados
```

---

## 🛠️ Passo a Passo para Replicar (Como fazer na sua máquina)

### 1. Instale as dependências

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 2. Baixe os arquivos

- `adult.data.txt` — dados brutos
- `tarefa_1_eda.ipynb` — notebook base

Coloque ambos na mesma pasta.

### 3. Carregue os dados com nomes de colunas

O arquivo não tem cabeçalho, então precisamos informar os nomes manualmente:

```python
import pandas as pd

# Lista com o nome de cada coluna, na ordem certa
nomes_colunas = [
    'age', 'workclass', 'fnlwgt', 'education', 'education-num',
    'marital-status', 'occupation', 'relationship', 'race', 'sex',
    'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income'
]

# Carrega o arquivo; sep=', ' porque os campos são separados por vírgula+espaço
df = pd.read_csv('adult.data.txt', names=nomes_colunas, sep=', ', engine='python')

# Mostra as 5 primeiras linhas para conferir se ficou certo
df.head()
```

### 4. Primeira inspeção dos dados

```python
# Mostra o tipo de cada coluna (int, float, object) e quantas linhas não-nulas existem
df.info()

# Estatísticas básicas: média, mínimo, máximo etc. (só para colunas numéricas)
df.describe()

# Conta quantas vezes aparece cada valor na coluna 'income'
df['income'].value_counts()
```

### 5. Identifique e trate valores ausentes

Neste dataset, valores faltantes estão disfarçados como `?` (um ponto de interrogação).

```python
# Substitui todos os '?' por NaN (o símbolo padrão de "vazio" no pandas)
df.replace('?', pd.NA, inplace=True)

# Conta quantos vazios existem em cada coluna
df.isnull().sum()

# Visualiza os vazios como um mapa de calor (quadradinhos escuros = vazio)
import seaborn as sns
sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')
```

### 6. Explore as distribuições

```python
# Histograma da idade: vê se a maioria das pessoas é jovem, velha, ou distribuída
df['age'].hist(bins=20, color='steelblue', edgecolor='black')
plt.title('Distribuição de Idades')
plt.xlabel('Idade')
plt.ylabel('Quantidade de pessoas')
plt.show()

# Boxplot de horas trabalhadas por semana separado por faixa de renda
# Isso mostra se quem trabalha mais horas tende a ganhar mais
sns.boxplot(x='income', y='hours-per-week', data=df)
plt.title('Horas trabalhadas por faixa de renda')
plt.show()
```

### 7. Analise a relação com a variável-alvo

```python
# Tabela cruzada: mostra quantas pessoas de cada nível de educação estão em cada faixa de renda
pd.crosstab(df['education'], df['income'], normalize='index') \
  .plot(kind='bar', stacked=True, figsize=(12, 5))
plt.title('Escolaridade vs. Renda')
plt.ylabel('Proporção')
plt.show()
```

### 8. Normalização das variáveis numéricas (opcional)

```python
from sklearn.preprocessing import StandardScaler

# Seleciona apenas as colunas numéricas
colunas_numericas = ['age', 'hours-per-week', 'capital-gain', 'capital-loss', 'fnlwgt']

# Cria o normalizador (transforma os dados para ter média 0 e desvio padrão 1)
scaler = StandardScaler()

# Aplica a transformação e salva em novas colunas com sufixo '_scaled'
df_scaled = df.copy()
df_scaled[colunas_numericas] = scaler.fit_transform(df[colunas_numericas])
```

---

## 🏆 O que aprendemos com o Resultado?

### Principais descobertas

- **Escolaridade importa muito:** pessoas com nível superior (`Bachelors`, `Masters`, `Doctorate`) têm proporcionalmente muito mais chances de ganhar acima de 50 mil dólares.
- **Valores ausentes estavam escondidos:** o dataset usa `?` no lugar de `NaN`, algo comum em dados reais. Precisamos tratar isso antes de qualquer análise.
- **Tabagismo da distribuição de idade:** a maioria das pessoas tem entre 25 e 50 anos, com poucos representantes nos extremos.
- **Horas trabalhadas:** quem ganha mais trabalha em média mais horas por semana, mas há muita variação — horas a mais sozinhas não garantem renda maior.
- **Colunas como `capital-gain` e `capital-loss`:** a maioria das pessoas tem valor zero, ou seja, são variáveis muito assimétricas (chamamos isso de *skewed*).

### Por que isso importa para o próximo passo?

Essa limpeza e entendimento dos dados é a **base de tudo**. Se você treinar um modelo de ML com dados sujos ou sem entender o que cada coluna significa, o modelo vai dar respostas erradas — mesmo que pareça funcionar. É como construir uma casa: sem uma boa fundação, não adianta o acabamento ser bonito.

Os dados limpos desta tarefa serão usados diretamente na **Tarefa 3 (Classificação)**.
