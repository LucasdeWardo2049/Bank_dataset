# Analise dos Resultados e Insights

## Resumo executivo

Este projeto compara modelos classicos de Machine Learning e redes neurais em PyTorch para prever a adesao de clientes a um deposito a prazo em campanhas telefonicas. A base usada e `data/bank_marketing.csv`, com 11.162 registros, 17 variaveis e alvo binario `y`, em que `yes=1` representa adesao e `no=0` representa nao adesao.

Foram avaliados dois cenarios:

- **Sem `duration`**: cenario operacional principal, pois a duracao da chamada nao e conhecida antes do contato.
- **Com `duration`**: benchmark diagnostico, util para medir o impacto da conversa, mas nao indicado para decisao pre-contato.

O melhor resultado geral foi o **LightGBM com duration**, com ROC-AUC de **0.9322**. No cenario operacional sem `duration`, o melhor resultado foi o **XGBoost sem duration**, com ROC-AUC de **0.7968**.

## Tecnicas utilizadas

### Preparacao dos dados

A preparacao dos dados usa as funcoes em `src/preprocessing.py`:

- carga do dataset local;
- remocao de duplicados;
- normalizacao de textos;
- preenchimento de ausentes com mediana para numericas e moda para categoricas;
- padronizacao do alvo para `y`, com `yes=1` e `no=0`;
- divisao treino/teste estratificada.

### Analise exploratoria

A EDA do notebook final avalia distribuicao do alvo, amostra balanceada, estatisticas descritivas, frequencias categoricas, relacao de variaveis com o alvo, distribuicoes numericas e correlacao entre variaveis numericas.

A amostra balanceada foi usada para facilitar a leitura visual das diferencas entre clientes que aderiram e nao aderiram.

### Pre-processamento

O pre-processamento usa `ColumnTransformer` com:

- `StandardScaler` para variaveis numericas;
- `OneHotEncoder(handle_unknown="ignore")` para variaveis categoricas.

Esse desenho permite treinar todos os modelos com uma representacao tabular consistente.

### Modelos classicos

Foram avaliados:

- Logistic Regression;
- Decision Tree;
- Random Forest;
- XGBoost;
- LightGBM.

Os modelos foram treinados em `Pipeline` com `GridSearchCV` e `StratifiedKFold`, otimizando ROC-AUC.

### Deep Learning

Foram testadas duas redes MLP:

- **MLP simples**: camada densa, ReLU, Dropout e saida binaria.
- **MLP profunda**: multiplas camadas densas, Batch Normalization, ReLU, Dropout e Early Stopping.

As redes usam `BCEWithLogitsLoss`, otimizador Adam e CUDA quando disponivel. A execucao confirmou uso da RTX 2060:

```text
Device: cuda
PyTorch: 2.7.1+cu118
GPU: NVIDIA GeForce RTX 2060
```

## Resultados gerais

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM com duration | 0.8688 | 0.8358 | 0.8998 | 0.8666 | 0.9322 | 1.4141 |
| MLP profunda com duration | 0.8558 | 0.8245 | 0.8837 | 0.8531 | 0.9238 | 4.0793 |
| MLP simples com duration | 0.8562 | 0.8270 | 0.8809 | 0.8531 | 0.9231 | 5.8989 |
| XGBoost com duration | 0.8464 | 0.8235 | 0.8601 | 0.8414 | 0.9228 | 1.4518 |
| Random Forest com duration | 0.8603 | 0.8193 | 0.9045 | 0.8598 | 0.9210 | 6.9926 |
| Logistic Regression com duration | 0.8294 | 0.8215 | 0.8176 | 0.8195 | 0.9071 | 0.4630 |
| Decision Tree com duration | 0.8218 | 0.7885 | 0.8526 | 0.8193 | 0.8944 | 0.8495 |
| XGBoost sem duration | 0.7443 | 0.8040 | 0.6087 | 0.6928 | 0.7968 | 1.6665 |
| LightGBM sem duration | 0.7349 | 0.7814 | 0.6115 | 0.6861 | 0.7937 | 1.3143 |
| Random Forest sem duration | 0.7309 | 0.7553 | 0.6389 | 0.6923 | 0.7872 | 7.2068 |
| MLP profunda sem duration | 0.7255 | 0.7764 | 0.5907 | 0.6710 | 0.7846 | 2.9683 |
| MLP simples sem duration | 0.7255 | 0.7757 | 0.5917 | 0.6713 | 0.7837 | 8.5053 |
| Logistic Regression sem duration | 0.6932 | 0.7112 | 0.5936 | 0.6471 | 0.7579 | 0.4453 |
| Decision Tree sem duration | 0.6856 | 0.6926 | 0.6049 | 0.6458 | 0.7378 | 0.9103 |

## Insights principais

### 1. `duration` tem grande impacto, mas causa vazamento operacional

O melhor ROC-AUC sem `duration` foi **0.7968**; com `duration`, subiu para **0.9322**. Isso mostra que a duracao da chamada e altamente informativa sobre a conversao.

No entanto, `duration` so existe depois da chamada. Portanto, ela nao deve ser usada para decidir quais clientes ligar antes da campanha. Seu melhor uso e diagnostico pos-campanha.

### 2. Melhor modelo para uso pre-campanha

O modelo mais indicado para priorizacao antes da chamada e o **XGBoost sem duration**, pois teve o melhor ROC-AUC operacional (**0.7968**) e precision alta (**0.8040**).

O **LightGBM sem duration** ficou muito proximo, com ROC-AUC **0.7937**, e tambem e uma alternativa forte por velocidade e simplicidade operacional.

### 3. Melhor modelo geral

O **LightGBM com duration** foi o melhor modelo geral:

- ROC-AUC: **0.9322**;
- Accuracy: **0.8688**;
- Recall: **0.8998**;
- F1: **0.8666**.

Esse resultado indica alta capacidade de separar clientes que aderem e nao aderem quando a informacao da chamada esta disponivel.

### 4. Boosting superou Deep Learning

As MLPs tiveram desempenho competitivo, principalmente com `duration`, mas nao superaram o melhor modelo classico. Isso e comum em dados tabulares estruturados, onde XGBoost e LightGBM costumam capturar interacoes nao lineares com menos complexidade.

### 5. Precision e recall devem refletir o custo da campanha

Os resultados usam threshold padrao de 0.5. Em uma campanha real, o ideal e ajustar esse threshold:

- aumentar precision quando o custo de contato for alto;
- aumentar recall quando perder clientes potenciais for mais caro;
- usar ranking por score quando houver uma capacidade fixa de contatos.

## Recomendacoes

1. Usar **XGBoost sem duration** ou **LightGBM sem duration** para selecao pre-campanha.
2. Usar **LightGBM com duration** para analise pos-campanha e diagnostico da qualidade da conversa.
3. Criar curva de lift/gain para decidir quantos clientes abordar por faixa de score.
4. Ajustar threshold com base no custo de falso positivo e falso negativo.
5. Aplicar SHAP ou permutation importance no melhor modelo operacional para explicar os fatores de adesao.
6. Revalidar os modelos em campanhas futuras para monitorar drift.

## Conclusao

Os resultados mostram que modelos de boosting sao a melhor escolha para este problema tabular. Para uso operacional, o foco deve ficar no cenario sem `duration`; para aprendizado de negocio, a diferenca entre os cenarios com e sem `duration` mostra que a qualidade e o tempo da interacao telefonica sao decisivos para a conversao.
