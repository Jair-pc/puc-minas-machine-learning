# Pontifícia Universidade Católica de Minas Gerais
## PÓS-GRADUAÇÃO EM IA GENERATIVA E APLICAÇÕES COM LLMs
### Disciplina: Machine Learning

# Trabalho Final: Ciência de Dados Aplicada — Do Zero ao Modelo Completo

## 🎯 O Desafio

Desenvolver um projeto completo de ciência de dados utilizando uma base pública de dados, aplicando técnicas de aprendizado supervisionado (ex: regressão, classificação) ou não supervisionado (ex: clustering, regras de associação), com foco na interpretação dos resultados e em possíveis aplicações práticas.

## Etapas do Trabalho

1. Identificação
Nome dos integrantes

Título do projeto

Fonte de Dados: base de dados utilizada (link)

2. Definição do Problema

Identificar o tipo de problema (classificação
Definir métricas de sucesso
Estabelecer objetivos claros e mensuráveis

3. Coleta e Preparação dos Dados

Coleta de dados relevantes
Verificação da qualidade dos dados
Identificação de dados faltantes e duplicatas
Análise preliminar da integridade dos dados

4. Análise Exploratória de Dados (EDA)

Análise estatística descritiva
Visualização de dados
Identificação de padrões e outliers
5. Pré-processamento dos Dados

Tratamento efetivo de dados faltantes (imputação)
Normalização/Padronização (se necessário)
Divisão em treino/teste
Preparação final para modelagem

6. Seleção e Treinamento do Modelo

Escolha de algoritmos apropriados
Treinamento / Ajuste de hiperparâmetro

7. Avaliação do Modelo

Aplicação de métricas de avaliação
Análise de performance
Validação em dados de teste
Análise de erros
 

8. Reflexão Crítica
Limitações do modelo

Possíveis aplicações reais

Sugestões de melhoria ou extensão futura

## 🎯 O Desafio (O que vamos resolver?)

Este é o projeto que une tudo que foi aprendido na disciplina. A ideia é simples: escolha um problema real que te interessa (mercado de trabalho, esportes, saúde, meio ambiente...), encontre dados públicos sobre ele, e construa um projeto completo de ciência de dados — da exploração até o modelo final, com interpretação dos resultados e senso crítico sobre o que o modelo pode ou não dizer.

**O trabalho pode ser feito em grupos de até 5 alunos.**

O projeto deve conter **todas as etapas do ciclo de vida de um projeto de dados**:
1. Definição do problema
2. Coleta e limpeza dos dados
3. Análise exploratória
4. Pré-processamento
5. Modelagem
6. Avaliação e reflexão crítica

---

## 📦 O que foi usado? (Ferramentas e Dados)

### Onde encontrar bases públicas de qualidade

| Fonte | Link | Tipos de dados |
|---|---|---|
| UCI ML Repository | https://archive.ics.uci.edu/ | Clássicos de ML |
| Kaggle Datasets | https://www.kaggle.com/datasets | Variado, muito ativo |
| IBGE | https://www.ibge.gov.br/ | Dados brasileiros |
| Data.gov | https://data.gov/ | Dados governamentais EUA |
| Our World in Data | https://ourworldindata.org/ | Saúde, economia, clima |
| Basedosdados.io | https://basedosdados.org/ | Dados públicos do Brasil |

### Exemplos de problemas por área

| Área | Problema | Tipo de algoritmo |
|---|---|---|
| Saúde | Prever diagnóstico de diabetes | Classificação |
| Esportes | Prever resultado de partidas | Classificação |
| Meio ambiente | Prever qualidade do ar | Regressão |
| Educação | Prever evasão escolar | Classificação |
| Finanças | Detectar fraude em transações | Classificação desbalanceada |
| Varejo | Agrupar clientes por comportamento | Clustering (não-supervisionado) |

### Stack mínima recomendada

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
```

---

## 🛠️ Passo a Passo para Replicar (Como fazer na sua máquina)

Este guia apresenta a estrutura recomendada para o notebook. Adapte os exemplos de código para o seu dataset.

### Etapa 1 — Identificação do projeto

```python
# ============================================================
# TRABALHO FINAL — CIÊNCIA DE DADOS APLICADA
# Disciplina: Machine Learning — PUC Minas 2026
# Integrantes: [Nome 1], [Nome 2], ..., [Nome 5]
# Dataset: [Nome do dataset] — [Link da fonte]
# Problema: [descreva em 1 frase o que o modelo vai prever]
# ============================================================
```

### Etapa 2 — Carregamento e primeira inspeção

```python
import pandas as pd

df = pd.read_csv('seu_dataset.csv')

# Visão geral: tipos de dados, tamanho, valores nulos
print(f"Tamanho: {df.shape[0]} linhas × {df.shape[1]} colunas")
df.info()

# Estatísticas descritivas para as colunas numéricas
df.describe()

# Checagem de valores ausentes
df.isnull().sum()[df.isnull().sum() > 0]
```

### Etapa 3 — Análise exploratória (EDA)

```python
import seaborn as sns
import matplotlib.pyplot as plt

# Distribuição da variável-alvo (sempre o primeiro gráfico!)
df['target'].value_counts().plot(kind='bar')
plt.title('Distribuição da variável-alvo')
plt.show()

# Correlação entre variáveis numéricas — identifica quais têm relação forte
plt.figure(figsize=(12, 8))
sns.heatmap(df.select_dtypes(include='number').corr(),
            annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Mapa de correlação')
plt.show()

# Para cada variável categórica: taxa de ocorrência do target por categoria
for col in df.select_dtypes(include='object').columns:
    if col != 'target':
        pd.crosstab(df[col], df['target'], normalize='index') \
          .plot(kind='bar', stacked=True, figsize=(10, 4))
        plt.title(f'Distribuição do target por {col}')
        plt.tight_layout()
        plt.show()
```

### Etapa 4 — Pré-processamento

```python
from sklearn.preprocessing import StandardScaler, LabelEncoder

df_proc = df.copy()

# 1. Tratamento de valores ausentes
# Opção A: remove linhas com nulos (use se forem poucos)
df_proc = df_proc.dropna()
# Opção B: imputa com a mediana (use se forem muitos)
# df_proc.fillna(df_proc.median(numeric_only=True), inplace=True)

# 2. Codifica variáveis categóricas
le = LabelEncoder()
for col in df_proc.select_dtypes(include='object').columns:
    df_proc[col] = le.fit_transform(df_proc[col])

# 3. Separa X e y
X = df_proc.drop('target', axis=1)
y = df_proc['target']

# 4. Normaliza (importante para KNN, SVM, Redes Neurais, Regressão Logística)
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# 5. Divide treino/teste
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
```

### Etapa 5 — Seleção e treinamento do modelo

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

# Modelo base: começa com algo simples para ter uma referência
modelo_base = LogisticRegression(max_iter=1000, random_state=42)
modelo_base.fit(X_train, y_train)

# Modelo principal com GridSearch para otimização
rf = RandomForestClassifier(random_state=42)

param_grid = {
    'n_estimators': [100, 200],          # quantidade de árvores na floresta
    'max_depth': [None, 10, 20],         # profundidade máxima de cada árvore
    'min_samples_split': [2, 5, 10]      # mínimo de amostras para dividir um nó
}

grid_rf = GridSearchCV(rf, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1)
grid_rf.fit(X_train, y_train)

print("Melhores parâmetros:", grid_rf.best_params_)
```

### Etapa 6 — Avaliação completa

```python
from sklearn.metrics import (classification_report, ConfusionMatrixDisplay,
                              roc_curve, auc)

melhor_modelo = grid_rf.best_estimator_
y_pred = melhor_modelo.predict(X_test)

# Relatório com todas as métricas
print(classification_report(y_test, y_pred))

# Matriz de confusão
ConfusionMatrixDisplay.from_estimator(melhor_modelo, X_test, y_test, cmap='Blues')
plt.title('Matriz de Confusão — Modelo Final')
plt.show()

# Importância das variáveis (só funciona no Random Forest)
importancias = pd.Series(
    melhor_modelo.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

importancias.head(15).plot(kind='bar', color='teal')
plt.title('Top 15 variáveis mais importantes')
plt.tight_layout()
plt.show()
```

### Etapa 7 — Reflexão crítica (escreva no notebook!)

Após o código, escreva uma célula Markdown com:

```markdown
## Reflexão Crítica

### Limitações do modelo
- [Ex: dataset pequeno → modelo pode não generalizar bem]
- [Ex: variáveis importantes ausentes → ex: dados socioeconômicos não disponíveis]
- [Ex: modelo não detecta mudanças ao longo do tempo (concept drift)]

### Possíveis aplicações reais
- [Como esse modelo poderia ser usado em um sistema real?]
- [Quem se beneficiaria com esse resultado?]

### Sugestões de melhoria
- [Mais dados, outras variáveis, modelos mais avançados?]
- [Monitoramento do modelo em produção?]
```

---

## 🏆 O que aprendemos com o Resultado?

### Estrutura de um projeto completo de DS

Um projeto de ciência de dados bem feito não é só código — é uma **história com começo, meio e fim**:

1. **Começo:** qual problema resolve? Para quem? Por quê importa?
2. **Meio:** o que os dados dizem? O que foi necessário limpar e preparar?
3. **Fim:** o modelo funciona? O que ele aprendeu? Onde ele falha?

### O que diferencia um projeto médio de um projeto excelente

| Aspecto | Projeto médio | Projeto excelente |
|---|---|---|
| EDA | Só histogramas básicos | Relaciona variáveis com o problema de negócio |
| Pré-processamento | Faz mecanicamente | Justifica cada decisão |
| Modelagem | Testa 1 modelo | Compara múltiplos, usa cross-validation |
| Avaliação | Só acurácia | Múltiplas métricas, análise dos erros |
| Reflexão | Não tem | Explica limitações e aplicações reais |

### Checklist de entrega

- [ ] Nome de todos os integrantes no início do notebook
- [ ] Fonte do dataset com link
- [ ] EDA com pelo menos 5 gráficos comentados
- [ ] Pré-processamento documentado (por que cada decisão foi tomada)
- [ ] Pelo menos 2 modelos comparados
- [ ] Tabela comparativa de métricas
- [ ] Reflexão crítica escrita (limitações + aplicações + melhorias)
- [ ] Código limpo e comentado
