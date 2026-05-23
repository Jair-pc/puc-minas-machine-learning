# Atividades de Machine Learning — PUC Minas 2026

Este repositório reúne as atividades práticas da disciplina de Machine Learning da pós-graduação da PUC Minas. Cada pasta contém um projeto independente com código, dados e documentação.

---

## Mapa das Tarefas

| Pasta | Tema | Algoritmos / Técnicas | Status |
|---|---|---|---|
| [Tarefa_01](./Tarefa_01/) | EDA — Censo Adulto | Pandas, Seaborn, EDA | ✅ Concluída |
| [Tarefa_02](./Tarefa_02/) | Regressão — Custos Médicos | Linear, Ridge, Lasso, Random Forest, XGBoost | ✅ Concluída |
| [Tarefa_03](./Tarefa_03/) | Classificação — Renda | KNN, SVM, Árvore de Decisão | ✅ Concluída |
| [Tarefa_04](./Tarefa_04/) | Modelagem Preditiva | Regressão Logística, Naive Bayes, Redes Neurais | ✅ Concluída |
| [Tarefa_05](./Tarefa_05/) | Otimização de Hiperparâmetros | GridSearchCV | ✅ Concluída |
| [Tarefa_Final](./Tarefa_Final/) | Projeto Final — Base Pública | Supervisionado ou Não-supervisionado | ✅ Concluída |

---

## Linha do Tempo do Projeto

```
Tarefa 1 (EDA)
   └─► Tarefa 3 (Classificação usa dataset da T1 já limpo)

Tarefa 2 (Regressão)
   └─► standalone

Tarefa 4 (Modelagem Preditiva)
   └─► Tarefa 5 (Otimização usa modelo da T4)

Tarefa Final
   └─► projeto completo independente
```

---

## Stack Tecnológico

- **Python 3.10+**
- `pandas` — manipulação de dados
- `numpy` — operações numéricas
- `matplotlib` / `seaborn` — visualizações
- `scikit-learn` — modelos de ML, métricas, pré-processamento
- `xgboost` — algoritmo de boosting (Tarefa 2)
- `jupyter notebook` — ambiente de execução

### Instalação rápida

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

---

## Como navegar

Cada pasta contém:

- `README.md` — explicação da tarefa em linguagem simples
- `*.ipynb` — notebook com código comentado, gráficos e análises

Abra o notebook com:

```bash
jupyter notebook
```

---

## Autor

Jair Pereira da Silva Júnior

Estudante de pós-graduação em Inteligência Artificial — PUC Minas, 2026.
