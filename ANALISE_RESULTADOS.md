# Analise dos Resultados e Insights

## Resumo executivo

O notebook `notebooks/EDA_Modeling.ipynb` foi reorganizado para replicar a pipeline do notebook de referencia `EDA_and_Modeling_FINAL.ipynb`. A modelagem agora segue a mesma estrutura:

1. preparacao de datasets **Baseline** e **Balanced**;
2. conversao manual de variaveis `yes/no` para `1/0`;
3. `pd.get_dummies` para variaveis categoricas;
4. analise de PCA;
5. treinamento com `StandardScaler -> PCA -> modelo`;
6. comparacao entre KNN, SVC, Random Forest, Gradient Boosting e DNN.

O melhor resultado por ROC-AUC foi o **Gradient Boosting Classifier (GBC) Baseline**, com ROC-AUC de **0.9107**. O melhor resultado por Accuracy foi o **Deep Neural Network (DNN) Balanced**, com Accuracy de **0.8522**.

## Tecnicas utilizadas

### Preparacao dos dados

A base local `data/bank_marketing.csv` e carregada, limpa e padronizada pelo projeto. A variavel alvo e `y`, em que `yes=1` indica adesao ao deposito e `no=0` indica nao adesao.

Foram criados dois datasets para reproduzir a referencia:

- **Baseline**: amostra com o mesmo tamanho do dataset balanceado, mas mantendo uma distribuicao natural mais proxima da base original.
- **Balanced**: amostra com quantidade igual de positivos e negativos.

### Pre-processamento da pipeline de referencia

A pipeline replica os passos do arquivo original:

- `default`, `housing` e `loan` sao convertidas de `yes/no` para `1/0`;
- `job`, `marital`, `education`, `contact`, `month` e `poutcome` passam por `pd.get_dummies(..., drop_first=True)`;
- variaveis dummy booleanas sao convertidas para inteiros;
- features sao separadas do alvo `y`;
- os dados sao divididos em treino e teste com `test_size=0.3` e `random_state=42`.

### PCA

Assim como no notebook de referencia, a PCA e aplicada apos `StandardScaler`. A intencao e reduzir e reorganizar o espaco de features antes dos modelos, alem de permitir a analise da variancia explicada por componente.

### Modelos classicos

Os modelos classicos usam `Pipeline` com tres etapas:

```text
StandardScaler -> PCA -> Classificador
```

Foram avaliados:

- K-Nearest Neighbour (KNN);
- Support Vector Classifier (SVC);
- Random Forest Classifier (RFC);
- Gradient Boosting Classifier (GBC).

Cada modelo usa `GridSearchCV`, otimizando **accuracy**, como no notebook de referencia.

### Deep Neural Network

O notebook original usa uma API antiga de Keras/TensorFlow. Nesta versao, a mesma ideia de DNN foi reproduzida em PyTorch para funcionar no ambiente atual com CUDA.

A arquitetura segue o desenho geral da referencia:

- camada densa com 128 neuronios;
- ReLU;
- Dropout de 0.5;
- segunda camada densa com 128 neuronios;
- ReLU;
- Dropout de 0.5;
- camada final binaria.

## Resultados gerais

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting Classifier (GBC) Baseline | 0.8346 | 0.8287 | 0.8260 | 0.8274 | 0.9107 | 158.8974 |
| Deep Neural Network (DNN) Baseline | 0.8390 | 0.7715 | 0.9442 | 0.8491 | 0.9058 | 48.4083 |
| Support Vector Classifier (SVC) Baseline | 0.8264 | 0.8320 | 0.7997 | 0.8155 | 0.9035 | 73.0517 |
| Deep Neural Network (DNN) Balanced | 0.8522 | 0.8021 | 0.9297 | 0.8612 | 0.9021 | 44.2210 |
| Random Forest Classifier (RFC) Baseline | 0.8336 | 0.8228 | 0.8326 | 0.8277 | 0.9015 | 32.4508 |
| Gradient Boosting Classifier (GBC) Balanced | 0.8283 | 0.8248 | 0.8275 | 0.8262 | 0.8986 | 147.9535 |
| Random Forest Classifier (RFC) Balanced | 0.8355 | 0.8249 | 0.8460 | 0.8353 | 0.8944 | 33.2956 |
| Support Vector Classifier (SVC) Balanced | 0.8182 | 0.8293 | 0.7949 | 0.8117 | 0.8938 | 98.1109 |
| K-Nearest Neighbour (KNN) Baseline | 0.7779 | 0.7964 | 0.7216 | 0.7571 | 0.8398 | 3.4371 |
| K-Nearest Neighbour (KNN) Balanced | 0.7665 | 0.7818 | 0.7304 | 0.7552 | 0.8369 | 2.3825 |

## Comparacao dos modelos balanceados

| Modelo | Accuracy balanceado |
| --- | ---: |
| KNN | 76.65 |
| SVC | 81.82 |
| Random Forest | 83.55 |
| Gradient Boosting | 82.83 |
| DNN | 85.22 |

No dataset balanceado, a **DNN** teve a maior accuracy, seguida por **Random Forest** e **Gradient Boosting**.

## Insights

### 1. Balanceamento melhora a leitura do recall

A comparacao Baseline vs Balanced ajuda a observar como os modelos tratam a classe positiva. O dataset balanceado tende a reduzir o vies contra a classe minoritaria e torna precision/recall mais interpretaveis.

### 2. DNN teve maior accuracy no dataset balanceado

A DNN Balanced atingiu **0.8522** de Accuracy e **0.9297** de Recall. Isso indica forte capacidade de capturar clientes aderentes, ainda que com Precision menor que alguns modelos classicos.

### 3. Gradient Boosting teve melhor ROC-AUC geral

O GBC Baseline teve ROC-AUC de **0.9107**, o maior da rodada. Isso indica boa capacidade de ranquear clientes aderentes acima dos nao aderentes.

### 4. KNN foi o modelo mais fraco

KNN teve os menores resultados, tanto no Baseline quanto no Balanced. Isso e esperado em dados tabulares com muitas variaveis dummy e PCA, onde fronteiras locais podem ficar menos estaveis.

### 5. Random Forest e SVC foram competitivos

Random Forest Balanced teve Accuracy de **0.8355** e F1 de **0.8353**. SVC Balanced teve ROC-AUC de **0.8938**. Ambos sao alternativas solidas dentro da pipeline da referencia.

## Limitacoes

- A pipeline replica a referencia e usa accuracy como metrica principal do `GridSearchCV`; para campanhas reais, ROC-AUC, recall, precision e lift tambem devem orientar a decisao.
- A variavel `duration` permanece na base, como no notebook original. Para selecao pre-contato, ela deve ser tratada com cuidado, pois so e conhecida depois da chamada.
- Os grids foram mantidos compactos para permitir execucao local em tempo razoavel.
- A DNN foi implementada em PyTorch, nao na API antiga de Keras usada pelo notebook original.

## Recomendacoes

1. Para seguir a referencia, usar a tabela balanceada como comparacao principal entre modelos.
2. Para ranking geral, observar ROC-AUC, onde GBC Baseline foi o melhor.
3. Para capturar mais clientes aderentes, observar recall, onde DNN teve destaque.
4. Em uso operacional, reavaliar a pipeline sem `duration` para evitar vazamento temporal.
5. Complementar a analise com curva de lift/gain e ajuste de threshold.

## Conclusao

A pipeline agora reproduz a estrutura do notebook de referencia com dados locais e ambiente atual. O resultado mostra que DNN, Random Forest e Gradient Boosting sao os modelos mais fortes nessa configuracao, enquanto KNN fica abaixo. Para decisao de negocio, o proximo passo e combinar essa pipeline replicada com uma avaliacao sem `duration` e com thresholds ajustados ao custo da campanha.
