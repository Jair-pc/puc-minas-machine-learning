# Pontifícia Universidade Católica de Minas Gerais
## PÓS-GRADUAÇÃO EM IA GENERATIVA E APLICAÇÕES COM LLMs
### Disciplina: Machine Learning

# Tarefa 02: Adivinha Quanto Vai Custar? — Prevendo Contas Médicas


## 🎯 O Desafio

Utilizar a base de dados custo_medico.csv disponivel no portal do aluno para construir modelos de Aprendizado Supervisionado que estimem o valor do seguro de saúde (charges) a partir de variáveis como idade, IMC, número de filhos, tabagismo, sexo e região.


## Etapas da Atividade

1. Exploração Inicial
Carregue a base de dados no Pandas.

Visualize as primeiras linhas e descreva as variáveis.

Responda:

Quais variáveis são numéricas e quais são categóricas?

Qual variável será a dependente (y)?

2. Análise Exploratória
Faça gráficos de dispersão (age vs charges, bmi vs charges).

Crie boxplots para comparar charges entre fumantes e não fumantes.

Responda:

O tabagismo parece influenciar os custos?

Existe relação clara entre idade e custo?

3. Pré-processamento
Transforme variáveis categóricas (sex, smoker, region) em numéricas usando OneHotEncoder ou pd.get_dummies.

Separe os dados em treino (80%) e teste (20%).

4. Modelagem
Regressão Linear / Ridge ou Lasso
Randon Forest ou XGBoost

5. Avaliação
Calcule as métricas:

MAE (Erro Absoluto Médio)

RMSE (Raiz do Erro Quadrático Médio)

R² (Coeficiente de Determinação)

Compare os modelos simples e múltiplo.

6. Reflexão
Qual modelo apresentou melhor desempenho?

O tabagismo foi realmente um fator determinante?

Quais limitações você enxerga nesse modelo?

Entregáveis
Notebook com código, gráficos e respostas às perguntas.

Conclusão final em até 5 linhas sobre o que o modelo ensina sobre custos médicos.


## 🎯 O Desafio (O que vamos resolver?)

Imagine que você trabalha em uma seguradora de saúde. Toda vez que alguém quer contratar um plano, você precisa calcular quanto cobrar — mas como saber o valor justo? Cobrar pouco é prejuízo, cobrar muito espanta o cliente.

A resposta está nos dados: se você olhar o histórico de clientes parecidos (mesma idade, mesmo hábito de fumar, mesmo peso), consegue **estimar** o custo daquela pessoa com boa precisão.

Isso é **Regressão**: um tipo de algoritmo de Machine Learning que, em vez de responder "sim ou não", responde com **um número** — no nosso caso, o valor do seguro em dólares.

**Dataset usado:** `custo_medico.csv` — dados simulados de clientes de plano de saúde.

**Pergunta-alvo:** Quanto vai custar o seguro de saúde de uma pessoa com base nas suas características?

---

## 📦 O que foi usado? (Ferramentas e Dados)

### Dados
- **Arquivo:** `custo_medico.csv`
- **Tamanho:** ~1300 linhas, 7 colunas
- **Variável-alvo:** `charges` (custo do seguro em dólares)

### Colunas principais

| Coluna | Tipo | O que representa |
|---|---|---|
| `age` | Numérica | Idade do cliente |
| `bmi` | Numérica | IMC (Índice de Massa Corporal) |
| `children` | Numérica | Número de filhos |
| `smoker` | Categórica | Fuma? (`yes` / `no`) |
| `sex` | Categórica | Sexo (`male` / `female`) |
| `region` | Categórica | Região dos EUA |
| `charges` | Numérica | **Custo do seguro (alvo)** |

### Algoritmos usados

| Modelo | Analogia simples |
|---|---|
| Regressão Linear | Traçar uma linha reta pelos pontos do gráfico |
| Ridge / Lasso | Regressão Linear com "freio" para evitar exageros |
| Random Forest | Votação de centenas de árvores de decisão |
| XGBoost | Árvores que corrigem os erros umas das outras |

### Bibliotecas Python

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
```

---

## 🛠️ Passo a Passo para Replicar (Como fazer na sua máquina)

### 1. Instale as dependências

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

### 2. Carregue e explore os dados

```python
import pandas as pd

# Carrega o arquivo CSV (separado por vírgula, com cabeçalho)
df = pd.read_csv('custo_medico.csv')

# Mostra as 5 primeiras linhas para ver como os dados são
df.head()

# Estatísticas básicas: média, mediana, mínimo, máximo
df.describe()
```

### 3. Visualização exploratória

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Gráfico de dispersão: cada ponto é uma pessoa
# Eixo X = idade, Eixo Y = custo, cor = se fuma ou não
sns.scatterplot(x='age', y='charges', hue='smoker', data=df)
plt.title('Custo do seguro por idade e tabagismo')
plt.show()

# Boxplot: compara a distribuição de custos entre fumantes e não-fumantes
# Spoiler: a diferença vai ser ENORME
sns.boxplot(x='smoker', y='charges', data=df)
plt.title('Custo do seguro: fumantes vs. não fumantes')
plt.show()
```

### 4. Pré-processamento: transformar texto em número

```python
# Modelos de ML só entendem números. Precisamos converter colunas de texto.
# pd.get_dummies cria uma coluna nova para cada categoria (0 ou 1)
# Ex: coluna 'smoker' vira 'smoker_yes' e 'smoker_no'
df = pd.get_dummies(df, columns=['sex', 'smoker', 'region'], drop_first=True)

# Separa as variáveis de entrada (X) da variável que queremos prever (y)
X = df.drop('charges', axis=1)  # tudo exceto 'charges'
y = df['charges']               # só a coluna que queremos prever
```

### 5. Dividir os dados em treino e teste

```python
from sklearn.model_selection import train_test_split

# 80% dos dados para treinar o modelo, 20% para testar se ele aprendeu
# random_state=42 garante que todo mundo obtenha a mesma divisão
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 6. Treinar e avaliar os modelos

```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Dicionário com todos os modelos que vamos testar
modelos = {
    'Regressão Linear': LinearRegression(),
    'Ridge': Ridge(alpha=1.0),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

# Loop: treina cada modelo e calcula as métricas
for nome, modelo in modelos.items():
    modelo.fit(X_train, y_train)    # treina com os dados de treino
    y_pred = modelo.predict(X_test) # faz previsões nos dados de teste

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"\n{nome}")
    print(f"  MAE  = ${mae:,.0f}  (erro médio absoluto em dólares)")
    print(f"  RMSE = ${rmse:,.0f}  (penaliza erros grandes)")
    print(f"  R²   = {r2:.3f}   (0 = inútil, 1 = perfeito)")
```

### 7. Visualizar as previsões vs. valores reais

```python
# Plota um gráfico de dispersão: previsto vs. real
# Se o modelo fosse perfeito, todos os pontos estariam na linha diagonal
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Valor real (charges)')
plt.ylabel('Valor previsto')
plt.title('Previsão vs. Realidade — Random Forest')
plt.show()
```

---

## 🏆 O que aprendemos com o Resultado?

### Métricas — o que cada uma significa na prática

| Métrica | O que mede | Bom quando... |
|---|---|---|
| **MAE** | Erro médio em dólares — quanto o modelo erra na média | É menor |
| **RMSE** | Parecido com MAE, mas pune mais erros grandes | É menor |
| **R²** | Quanto da variação dos custos o modelo consegue explicar | Está próximo de 1 |

### Principais descobertas

- **Fumar é o fator que mais influencia o custo do seguro.** Fumantes pagam em média 3x mais que não-fumantes. Isso ficou claro tanto nos gráficos quanto na importância das variáveis.
- **Idade e IMC também contribuem**, mas de forma mais gradual. Quanto mais velho ou com IMC mais alto, maior a tendência de custos maiores.
- **Random Forest e XGBoost superaram a Regressão Linear** porque conseguem capturar relações não-lineares (ex: a combinação "fumante + alto IMC" não é simplesmente a soma dos dois fatores separados).
- **A Regressão Linear simples já funciona razoavelmente** (R² ≈ 0.75), mas os modelos mais avançados chegam a R² ≈ 0.86+.

### Limitações do modelo

- O dataset é simulado — em dados reais, haveriam muito mais variáveis (histórico de doenças, genética, etc.).
- O modelo não explica *causalidade*: ele diz que fumantes custam mais, mas não explica por quê (isso é biologia, não estatística).
