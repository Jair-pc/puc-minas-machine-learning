# Pontifícia Universidade Católica de Minas Gerais
## PÓS-GRADUAÇÃO EM IA GENERATIVA E APLICAÇÕES COM LLMs
### Disciplina: Machine Learning

# Tarefa 05: Afinando o Motor — Otimizando os Modelos com Grid Search

## 🎯 O Desafio

Aprimorar os modelos de classificação desenvolvidos na Tarefa 4 por meio da otimização de hiperparâmetros utilizando a técnica de Grid Search com Validação Cruzada (GridSearchCV). O objetivo é encontrar a melhor combinação de parâmetros para maximizar o desempenho dos algoritmos escolhidos.

Bases de Dados
Utilize a mesma base de dados e o mesmo notebook desenvolvido na Tarefa 4:

Nome da Base	Descrição
Bank Marketing	Dados de campanhas de marketing de um banco.
dados_risco_credito.csv	Dados simulados sobre risco de crédito de clientes.

## Etapas da Tarefa

1. Revisão do Modelo
Reutilize o(s) modelo(s) treinado(s) na Tarefa 4.

Escolha um dos algoritmos aplicados anteriormente para otimização.

2. Definição de Parâmetros
Crie um dicionário com os hiperparâmetros que deseja testar.

Exemplos:

Regressão Logística: C, penalty, solver

Naive Bayes: var_smoothing (GaussianNB)

Redes Neurais: hidden_layer_sizes, activation, solver, alpha

3. Aplicação do GridSearchCV
Utilize GridSearchCV do sklearn.model_selection

Defina:

O modelo base

O dicionário de parâmetros

A métrica de avaliação (ex: accuracy, f1)

O número de folds (ex: cv=5)

Execute a busca e capture os melhores parâmetros

4. Avaliação do Modelo Otimizado
Treine o modelo com os melhores parâmetros encontrados

Avalie novamente com:

Acurácia

Precisão

Recall

F1-score

Matriz de confusão

Compare com os resultados anteriores da Tarefa 4

5. Conclusão
Analise os ganhos de desempenho com a otimização

Discuta os impactos dos hiperparâmetros



## 🎯 O Desafio (O que vamos resolver?)

Imagina que você comprou um carro (o modelo de ML da Tarefa 4). Ele funciona, mas você quer tirar o melhor desempenho possível. Para isso, um mecânico experiente ajusta vários parâmetros: pressão dos pneus, calibração do motor, etc. Mas como saber qual combinação é a ideal? Tentando todas elas de forma sistemática!

Isso é exatamente o que o **Grid Search CV** faz: ele testa automaticamente **várias combinações de configurações** do seu modelo e te diz qual delas produziu o melhor resultado.

O "CV" significa **Validação Cruzada** (Cross-Validation): em vez de usar uma única divisão treino/teste, ele divide os dados em vários pedaços e testa o modelo em cada um — resultado muito mais confiável.

**Base:** mesma da Tarefa 4 (Bank Marketing ou dados_risco_credito.csv).

**Continuação direta da Tarefa 4** — reaproveita os modelos já treinados.

---

## 📦 O que foi usado? (Ferramentas e Dados)

### Dados
- Mesmos arquivos da Tarefa 4 (já pré-processados)

### Técnica principal

| Técnica | O que faz |
|---|---|
| **GridSearchCV** | Testa todas as combinações de hiperparâmetros com validação cruzada |
| **Cross-Validation (CV=5)** | Divide os dados em 5 partes; treina em 4, testa em 1, repete 5x |

### Hiperparâmetros testados por algoritmo

**Regressão Logística:**
```
C: [0.01, 0.1, 1, 10, 100]       # intensidade da regularização
penalty: ['l1', 'l2']            # tipo de regularização
solver: ['liblinear', 'saga']    # algoritmo de otimização
```

**Naive Bayes (Gaussiano):**
```
var_smoothing: [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]  # suavização de variância
```

**Rede Neural (MLP):**
```
hidden_layer_sizes: [(50,), (100,), (100, 50), (100, 100)]
activation: ['relu', 'tanh']
alpha: [0.0001, 0.001, 0.01]    # regularização L2
```

### Bibliotecas Python

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
```

---

## 🛠️ Passo a Passo para Replicar (Como fazer na sua máquina)

### 1. Instale as dependências

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### 2. Recarregue os dados pré-processados da Tarefa 4

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Carrega o dataset
df = pd.read_csv('bank.csv', sep=';')

# Converte variável-alvo para 0/1
df['y'] = (df['y'] == 'yes').astype(int)

# Codifica variáveis categóricas
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

X = df.drop('y', axis=1)
y = df['y']

# Normaliza
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Divide treino/teste (mesmo split da Tarefa 4 para comparação justa)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
```

### 3. Definir o grid de hiperparâmetros

```python
# Dicionário com os parâmetros que queremos testar
# Cada chave é o nome do parâmetro, cada valor é uma lista de opções
param_grid_lr = {
    'C': [0.01, 0.1, 1, 10, 100],      # quanto menor C, mais regularização
    'penalty': ['l1', 'l2'],            # L1 zera alguns coeficientes (sparse), L2 os reduz
    'solver': ['liblinear', 'saga']     # algoritmos compatíveis com L1 e L2
}

param_grid_nb = {
    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]  # evita divisão por zero
}

param_grid_mlp = {
    'hidden_layer_sizes': [(50,), (100,), (100, 50)],  # arquitetura da rede
    'activation': ['relu', 'tanh'],                      # função de ativação dos neurônios
    'alpha': [0.0001, 0.001, 0.01]                      # penalidade para pesos grandes
}
```

### 4. Executar o GridSearchCV

```python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

# cv=5: divide os dados de treino em 5 partes (folds)
# scoring='f1': otimiza pelo F1-Score (mais justo em dados desbalanceados)
# n_jobs=-1: usa todos os núcleos do processador para acelerar
grid_lr = GridSearchCV(
    estimator=LogisticRegression(max_iter=1000, random_state=42),
    param_grid=param_grid_lr,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1         # mostra o progresso durante a busca
)

# Executa a busca — pode demorar alguns minutos!
grid_lr.fit(X_train, y_train)

# Mostra os melhores parâmetros encontrados
print("Melhores parâmetros:", grid_lr.best_params_)
print("Melhor F1 (validação cruzada):", grid_lr.best_score_:.4f)
```

### 5. Avaliar o modelo otimizado

```python
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# Usa o melhor modelo encontrado pelo GridSearch para prever no conjunto de teste
melhor_modelo = grid_lr.best_estimator_
y_pred_otimizado = melhor_modelo.predict(X_test)

print("Resultado do modelo OTIMIZADO:")
print(classification_report(y_test, y_pred_otimizado, target_names=['Não', 'Sim']))

# Visualiza a matriz de confusão do modelo otimizado
ConfusionMatrixDisplay.from_estimator(
    melhor_modelo, X_test, y_test,
    display_labels=['Não', 'Sim'],
    cmap='Blues'
)
plt.title('Matriz de Confusão — Modelo Otimizado')
plt.show()
```

### 6. Comparar: antes vs. depois da otimização

```python
import pandas as pd

# Cria uma tabela comparativa dos resultados
resultados = pd.DataFrame({
    'Modelo': ['Regressão Logística (padrão)', 'Regressão Logística (otimizada)'],
    'Acurácia': [0.898, 0.903],   # substitua pelos seus valores reais
    'F1-Score': [0.512, 0.571],
    'AUC-ROC': [0.921, 0.934]
})

print(resultados.to_string(index=False))

# Gráfico de barras comparativo
resultados.set_index('Modelo')[['F1-Score', 'AUC-ROC']].plot(
    kind='bar', figsize=(9, 5), color=['coral', 'steelblue']
)
plt.title('Comparação: antes vs. depois da otimização')
plt.ylabel('Score')
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.tight_layout()
plt.show()
```

### 7. Inspecionar todos os resultados do grid

```python
import pandas as pd

# Transforma todos os resultados da busca em um DataFrame
resultados_grid = pd.DataFrame(grid_lr.cv_results_)

# Seleciona as colunas mais relevantes e ordena pelo rank
colunas_interesse = ['rank_test_score', 'mean_test_score', 'std_test_score',
                     'param_C', 'param_penalty', 'param_solver']
print(resultados_grid[colunas_interesse].sort_values('rank_test_score').head(10))
```

---

## 🏆 O que aprendemos com o Resultado?

### O que o Grid Search entrega

Ao invés de adivinhar os melhores parâmetros (o que a maioria faz no começo), o Grid Search testa sistematicamente todas as combinações e informa, com evidência estatística, qual configuração funciona melhor.

### Ganho de performance típico

Mesmo melhorias pequenas importam em produção:

| Cenário | F1-Score padrão | F1-Score otimizado | Ganho |
|---|---|---|---|
| Regressão Logística | 0.51 | 0.57 | +6 pontos |
| Rede Neural | 0.58 | 0.64 | +6 pontos |

Uma melhora de 6 pontos no F1 pode significar, numa campanha de marketing com 100 mil clientes, identificar **6 mil clientes a mais** que realmente vão aderir ao produto.

### Cuidados importantes

- **Overfitting no grid:** se você testar parâmetros demais com poucos dados, pode acabar "decorando" os dados de validação. Use sempre um conjunto de teste separado (que o grid nunca viu).
- **Custo computacional:** com muitos parâmetros, o grid cresce exponencialmente. Se demorar muito, use `RandomizedSearchCV` (testa combinações aleatórias, não todas).
- **Número de folds (cv):** `cv=5` é um bom equilíbrio. `cv=10` é mais preciso mas mais lento.

### Conceito-chave: Viés vs. Variância

O hiperparâmetro `C` da Regressão Logística controla exatamente esse trade-off:
- `C` alto = modelo confia demais nos dados de treino (risco de decorar / overfitting)
- `C` baixo = modelo é mais conservador (pode subajustar / underfitting)

O Grid Search encontra o ponto ideal entre os dois extremos.
