# Sobre o Dataset e o Experimento

Projeto: Bank Marketing Campaign  
Base principal: `data/bank_marketing.csv`  
Notebook principal: `notebooks/EDA_Modeling.ipynb`  
Benchmark automatico: `notebooks/LazyPredict_CUDA_Comparison.ipynb`

## Protocolo Atual

Os notebooks estao configurados para uma avaliacao operacional:

- Usar somente a amostra **Balanced**.
- Remover `duration` antes da modelagem.
- Usar split treino/teste 70/30.
- Usar `random_state = 42`.
- Usar `stratify=y` para manter a proporcao das classes no treino e no teste.

Essa configuracao e mais realista para selecionar clientes antes da chamada, porque `duration` so e conhecida depois que a ligacao termina.

## O Que o Dataset Mede

O dataset vem de campanhas de marketing telefonico de uma instituicao bancaria. O objetivo e prever se um cliente vai assinar um deposito a prazo.

A variavel alvo original e `deposit`, padronizada no projeto como `y`:

- `yes = 1`: cliente aderiu ao deposito.
- `no = 0`: cliente nao aderiu ao deposito.

Apesar de o termo churn aparecer em alguns contextos, este dataset nao mede cancelamento. A formulacao correta e previsao de adesao, conversao ou resposta positiva a campanha.

## Tamanho e Estrutura

Base original local:

- 11.162 registros.
- 17 colunas.
- 5.289 exemplos `yes`.
- 5.873 exemplos `no`.
- 0 linhas duplicadas detectadas.
- Nenhum valor ausente detectado no CSV local.

Amostra usada agora:

- 5.289 exemplos positivos.
- 5.289 exemplos negativos sorteados da classe `no`.
- 10.578 registros no total.
- `duration` removida.
- 41 features apos codificacao com dummies.

## Colunas Originais

As colunas originais sao:

`age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan`, `contact`, `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome`, `deposit`.

Colunas numericas usadas depois da remocao de `duration`:

- `age`: idade do cliente.
- `balance`: saldo medio anual.
- `day`: dia do contato.
- `campaign`: numero de contatos feitos na campanha atual.
- `pdays`: dias desde o ultimo contato em campanha anterior.
- `previous`: numero de contatos antes da campanha atual.

Colunas categoricas importantes:

- `job`: profissao.
- `marital`: estado civil.
- `education`: escolaridade.
- `default`: inadimplencia.
- `housing`: financiamento habitacional.
- `loan`: emprestimo pessoal.
- `contact`: tipo de contato.
- `month`: mes do contato.
- `poutcome`: resultado da campanha anterior.

## Por Que Remover `duration`

`duration` representa a duracao da chamada. Ela costuma ser muito preditiva, porque chamadas mais longas geralmente indicam maior interesse.

O problema e que essa variavel so existe depois da chamada. Se o modelo for usado antes do contato, incluir `duration` seria vazamento de informacao.

Resposta curta para apresentacao:

> Removi `duration` porque ela nao esta disponivel antes da ligacao. Assim, o experimento fica mais realista para selecionar clientes antes da campanha.

## Por Que Usar Somente Balanced

A base original e moderadamente desbalanceada, com mais exemplos `no` do que `yes`.

O experimento atual usa amostra balanceada para:

- Comparar modelos em uma distribuicao 50/50.
- Dar o mesmo peso inicial para clientes que aderiram e nao aderiram.
- Facilitar a interpretacao de Precision, Recall e F1.
- Reduzir vies para a classe majoritaria.

Risco tecnico:

- O balanceamento por undersampling descarta parte da classe `no`.
- Isso pode remover informacoes uteis sobre clientes que nao convertem.

## Preprocessamento

O projeto usa funcoes de `src/preprocessing.py` para:

- Carregar o CSV local.
- Remover duplicados.
- Padronizar nomes e textos.
- Tratar ausentes quando existirem.
- Transformar `deposit` em `y`.

Nos notebooks, o preprocessamento de modelagem faz:

- Conversao de `default`, `housing` e `loan` de `yes/no` para `1/0`.
- Remocao de `duration`.
- `pd.get_dummies` para variaveis categoricas.
- `drop_first=True` para evitar dummies perfeitamente redundantes.

## Notebook Principal

O notebook `EDA_Modeling.ipynb` possui tres blocos principais de modelagem.

### Experimento Base

Modelos treinados:

- K-Nearest Neighbour (KNN).
- Support Vector Classifier (SVC).
- Random Forest Classifier (RFC).
- Gradient Boosting Classifier (GBC).
- Deep Neural Network (DNN) em PyTorch.

Os modelos classicos usam:

`StandardScaler -> PCA -> Classificador`

Tambem usam `GridSearchCV` com:

- `cv = 3`.
- `scoring = "accuracy"`.
- `random_state = 42` quando aplicavel.

A DNN usa:

- PyTorch.
- Duas camadas ocultas de 128 neuronios.
- ReLU.
- Dropout de 0.5.
- `BCEWithLogitsLoss`.
- Adam com `lr = 0.01`.
- 100 epocas.
- GPU/CUDA quando disponivel.

Resultados atuais do experimento base, sem `duration`:

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting Balanced no duration | 0.7079 | 0.7374 | 0.6459 | 0.6886 | 0.7713 |
| Random Forest Balanced no duration | 0.7026 | 0.7240 | 0.6547 | 0.6876 | 0.7610 |
| DNN Balanced no duration | 0.7054 | 0.8483 | 0.5003 | 0.6294 | 0.7441 |
| KNN Balanced no duration | 0.6894 | 0.7553 | 0.5602 | 0.6433 | 0.7359 |
| SVC Balanced no duration | 0.6629 | 0.7436 | 0.4972 | 0.5959 | 0.7352 |

### LazyPredict Champion Tuning

Foi adicionada uma secao nova ao final do `EDA_Modeling.ipynb` chamada **LazyPredict Champion Tuning**.

Ela faz:

- Leitura de `outputs/lazypredict_results_balanced_without_duration.csv`.
- Ranking por `ROC-AUC`, `F1_Positive` e `Recall_Positive`.
- Escolha de 3 candidatos.
- Retreino controlado no mesmo split balanced sem `duration`.
- Tuning de hiperparametros com `RandomizedSearchCV`.
- Otimizacao inicial por `ROC-AUC`.
- Ajuste de threshold conforme custo de falso positivo e falso negativo.
- Avaliacao de ensembles por media de probabilidades.

Os 3 candidatos escolhidos foram:

| Modelo | Motivo |
| --- | --- |
| CatBoostClassifier | Melhor ROC-AUC no LazyPredict |
| LGBMClassifier | Segundo melhor ROC-AUC e tempo baixo |
| RandomForestClassifier | Melhor F1_Positive e bom Recall_Positive |

Metricas desses candidatos no LazyPredict:

| Modelo | Accuracy | Precision_Positive | Recall_Positive | F1_Positive | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CatBoostClassifier | 0.7278 | 0.7770 | 0.6389 | 0.7012 | 0.7895 |
| LGBMClassifier | 0.7196 | 0.7587 | 0.6440 | 0.6967 | 0.7820 |
| RandomForestClassifier | 0.7224 | 0.7532 | 0.6616 | 0.7045 | 0.7780 |

Importante: a secao de tuning ainda precisa ser executada para gerar os resultados tunados finais.

Depois da primeira rodada tunada, os melhores modelos individuais ficaram proximos em `ROC-AUC`, mas o maior ganho apareceu no ajuste de threshold e na combinacao de probabilidades. Por isso, a versao atual da secao tambem testa:

- `SoftVoting_Cat_LGB_RF`: media das probabilidades de CatBoost, LightGBM e RandomForest.
- `SoftVoting_Cat_LGB`: media das probabilidades de CatBoost e LightGBM.
- `SoftVoting_Cat_RF`: media das probabilidades de CatBoost e RandomForest.

A comparacao principal `all_results_with_tuned_lazy_candidates.csv` agora usa a estrategia `best_f1`, porque o objetivo imediato passou a ser melhorar o equilibrio entre Precision e Recall. As estrategias de custo (`min_cost`) e recall (`recall_priority`) continuam sendo salvas em `tuned_lazy_candidates_results.csv`.

Resultados atuais depois da inclusao dos ensembles:

| Modelo | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SoftVoting_Cat_LGB | 0.375 | 0.6947 | 0.6606 | 0.8009 | 0.7240 | 0.7878 |
| SoftVoting_Cat_LGB_RF | 0.370 | 0.6900 | 0.6525 | 0.8129 | 0.7239 | 0.7884 |
| SoftVoting_Cat_RF | 0.395 | 0.6975 | 0.6696 | 0.7801 | 0.7206 | 0.7887 |
| LGBMClassifier | 0.390 | 0.7016 | 0.6782 | 0.7675 | 0.7201 | 0.7848 |
| CatBoostClassifier | 0.390 | 0.6944 | 0.6644 | 0.7858 | 0.7200 | 0.7884 |

Leitura rapida: o melhor `F1` ficou com `SoftVoting_Cat_LGB`, enquanto o maior `ROC-AUC` entre os tunados ficou muito proximo entre `SoftVoting_Cat_RF`, `CatBoostClassifier` e `SoftVoting_Cat_LGB_RF`. Isso sugere que o ganho principal veio do threshold e do ensemble, nao de um unico modelo isolado.

### Advanced Final Candidate Evaluation

Foi adicionada uma secao final chamada **Advanced Final Candidate Evaluation** para tentar superar os resultados atuais sem misturar experimentos.

Essa rodada mantem o protocolo principal:

- Somente amostra **Balanced**.
- `duration` removida antes do treino.
- Split 70/30 estratificado.
- `random_state = 42`.
- Tuning apenas nos candidatos finais.
- `cv = 5` somente nessa etapa final.

Novas features sem vazamento:

| Feature | Definicao | Motivo |
| --- | --- | --- |
| `was_previously_contacted` | `pdays != -1` | indica historico de contato anterior |
| `campaign_log` | `log1p(campaign)` | reduz assimetria do numero de contatos |
| `balance_log_signed` | `sign(balance) * log1p(abs(balance))` | suaviza saldos altos preservando saldo negativo |
| `age_group` | faixas `18-29`, `30-39`, `40-49`, `50-59`, `60+` | captura efeitos nao lineares simples da idade |

Candidatos retunados:

- `CatBoostClassifier`
- `LGBMClassifier`
- `RandomForestClassifier`
- `SoftVoting_Cat_LGB`
- `SoftVoting_Cat_LGB_RF`

Buscas feitas separadamente por:

- `roc_auc`
- `average_precision`
- `f1`

Tambem foi adicionada calibracao de probabilidades com `CalibratedClassifierCV(method="sigmoid", cv=5)` para comparar modelos e ensembles calibrados contra nao calibrados.

Arquivos salvos pela rodada avancada principal:

- `outputs/advanced_tuned_results_without_duration.csv`
- `outputs/advanced_threshold_grid_without_duration.csv`
- `outputs/final_model_recommendation_without_duration.csv`

Importante: esses arquivos nao sobrescrevem `all_results.csv` nem `all_results_with_tuned_lazy_candidates.csv`.

### Diagnostico Separado Com Duration

Tambem foi adicionada uma secao diagnostica com `duration`.

Ela usa:

- a mesma amostra **Balanced**;
- as mesmas features novas;
- `duration` incluida apenas nessa secao;
- os melhores parametros encontrados na rodada avancada sem `duration`.

Esse resultado serve apenas para mostrar o teto de performance quando a duracao da chamada e conhecida. Ele nao entra no ranking principal e e salvo separadamente em:

- `outputs/diagnostic_with_duration_results.csv`

Resposta curta para apresentacao:

> O modelo principal nao usa `duration`. Eu rodei uma versao diagnostica com `duration` apenas para mostrar quanto desempenho seria possivel se essa informacao existisse, mas ela nao foi misturada ao resultado final.

## Benchmark com LazyPredict

O notebook `LazyPredict_CUDA_Comparison.ipynb` usa `LazyClassifier` para testar varios classificadores rapidamente.

Configuracao atual:

- Somente Balanced.
- Sem `duration`.
- Split 70/30 estratificado.
- `use_gpu=True` quando CUDA estiver disponivel.

Observacao importante:

> LazyPredict pode solicitar GPU, mas muitos modelos do scikit-learn continuam rodando em CPU. Aceleracao por GPU depende de bibliotecas como XGBoost, LightGBM ou CatBoost e da forma como elas foram instaladas.

## Ajuste de Threshold

A nova secao do notebook principal avalia thresholds de `0.05` a `0.95`.

Estrategias comparadas:

- `default_0.50`: corte padrao.
- `best_f1`: maior F1.
- `min_cost`: menor custo, usando `FP_COST` e `FN_COST`.
- `recall_priority`: maior Recall mantendo uma Precision minima.

Parametros de negocio configuraveis:

- `FP_COST = 1.0`: custo de abordar um cliente que nao converteria.
- `FN_COST = 2.0`: custo de perder um cliente que converteria.
- `MIN_PRECISION_FOR_RECALL = 0.65`: precision minima para a estrategia focada em Recall.

Resposta curta para apresentacao:

> Depois de treinar os modelos, eu nao dependo apenas do threshold 0.5. Eu avalio thresholds alternativos para equilibrar Precision, Recall e custo de negocio.

## Arquivos de Resultado

Arquivos atuais do experimento base:

- `outputs/all_results.csv`
- `outputs/ml_results_detailed.csv`
- `outputs/dl_results_detailed.csv`
- `outputs/run_metadata.csv`

Arquivos atuais do LazyPredict:

- `outputs/lazypredict_results_balanced_without_duration.csv`
- `outputs/lazypredict_balanced_without_duration.csv`
- `outputs/lazypredict_predictions_balanced_without_duration.csv`
- `outputs/experiment_vs_lazypredict_balanced_without_duration.csv`

Arquivos esperados apos executar a secao **LazyPredict Champion Tuning**:

- `outputs/tuned_lazy_candidates_results.csv`
- `outputs/tuned_lazy_candidates_threshold_grid.csv`
- `outputs/all_results_with_tuned_lazy_candidates.csv`

Arquivos esperados apos executar a secao **Advanced Final Candidate Evaluation**:

- `outputs/advanced_tuned_results_without_duration.csv`
- `outputs/advanced_threshold_grid_without_duration.csv`
- `outputs/final_model_recommendation_without_duration.csv`
- `outputs/diagnostic_with_duration_results.csv`

## Perguntas Provaveis e Respostas

### Qual e o objetivo do projeto?

Prever se um cliente vai aderir a um deposito a prazo apos uma campanha de marketing bancario.

### Isso e churn?

Nao. Churn significa cancelamento ou abandono. Aqui o alvo e adesao a uma oferta. O mais correto e chamar de previsao de conversao.

### Por que usar classificacao binaria?

Porque a resposta esperada tem duas classes: aderiu (`yes`) ou nao aderiu (`no`).

### Por que balancear a base?

Para dar o mesmo peso para as classes positiva e negativa durante o experimento e avaliar melhor metricas como Recall e F1.

### Por que remover `duration`?

Porque `duration` so e conhecida depois da chamada. Usar essa coluna antes da chamada seria vazamento de informacao.

### O que e PCA?

PCA transforma as features em componentes principais que concentram variancia. Ele ajuda a reduzir dimensionalidade apos os dummies, mas diminui a interpretabilidade direta das variaveis.

### Por que os modelos campeoes nao usam PCA?

Na secao de tuning, CatBoost, LightGBM e RandomForest sao treinados diretamente nas features codificadas. Modelos baseados em arvores geralmente lidam bem com dados tabulares e nao precisam de PCA. Isso tambem preserva melhor a estrutura original das variaveis.

### Por que usar `StandardScaler`?

No experimento base, `StandardScaler` e importante para KNN, SVC, PCA e rede neural. Ele evita que variaveis numericas com escala maior dominem o treinamento.

### Qual metrica e mais importante?

Depende do negocio:

- `Recall`: importante se a prioridade for encontrar o maximo de clientes interessados.
- `Precision`: importante se contatos falsos positivos forem caros.
- `F1`: bom equilibrio entre Precision e Recall.
- `ROC-AUC`: boa medida geral de separacao entre classes.

### Qual modelo escolher agora?

Com os resultados atuais, a melhor escolha para equilibrio geral e `SoftVoting_Cat_LGB` com threshold `0.375`, pois teve o maior F1. Se a prioridade for Recall mais alto, `SoftVoting_Cat_LGB_RF` tambem e forte, com Recall acima de `0.81`. Se a prioridade for ROC-AUC, `SoftVoting_Cat_RF` e CatBoost ficam muito competitivos.

Depois de executar a rodada avancada, a decisao deve ser confirmada em `outputs/final_model_recommendation_without_duration.csv`. A expectativa tecnica continua sendo:

- `SoftVoting_Cat_LGB` como provavel modelo final se o objetivo for maior F1.
- `SoftVoting_Cat_LGB_RF` se o objetivo for Recall maior.

### O que dizer sobre os resultados antigos com `duration`?

> Os resultados antigos foram descartados porque incluiam uma variavel que nao estaria disponivel antes da chamada. A nova rodada usa somente base balanceada e remove `duration`, que e a forma mais adequada para uma previsao pre-contato.

## Conclusao Tecnica

O experimento atual esta mais defensavel para apresentacao porque:

- Usa base balanceada.
- Remove `duration` para evitar vazamento.
- Compara modelos base tradicionais, DNN e LazyPredict.
- Seleciona os 3 melhores candidatos para retreino controlado.
- Inclui ajuste de threshold alinhado a custo de negocio.

O proximo passo pratico e executar a secao **Advanced Final Candidate Evaluation** no final do `EDA_Modeling.ipynb` e usar os CSVs novos para confirmar se a rodada com features extras, `cv=5`, multiplas metricas e calibracao supera o melhor F1 atual de `0.7240`.
