# Bank Marketing Campaign

Projeto de classificacao binaria para prever se um cliente vai aderir a um deposito a prazo em uma campanha bancaria.

## Protocolo Principal

O resultado principal do projeto usa um cenario operacional:

- Amostra `Balanced`.
- Split treino/teste 70/30 com `stratify=y`.
- `random_state=42`.
- Remocao de `duration` antes do treino.
- Avaliacao por Accuracy, Precision, Recall, F1, ROC-AUC e Average Precision.

`duration` nao entra no modelo principal porque representa a duracao da chamada. Essa informacao so existe depois do contato, entao usa-la para prever antes da chamada causaria vazamento de informacao.

- Arquivo original no workspace: `dataset.csv` 
- Arquivo padronizado do projeto: `data/bank_marketing.csv`
- Registros: 11.162
- Variaveis: 17
- Alvo original: `deposit`
- Alvo modelado: `y`, com `yes=1` e `no=0`
- Distribuicao do alvo: `no=5.873` e `yes=5.289`

## Rodadas de Modelagem

O notebook principal e `notebooks/EDA_Modeling.ipynb`.

1. Experimento base: KNN, SVC, Random Forest, Gradient Boosting e DNN.
2. LazyPredict Champion Tuning: retreino controlado dos melhores candidatos encontrados pelo LazyPredict.
3. Advanced Final Candidate Evaluation: nova rodada final com features sem vazamento, `cv=5`, tuning por `roc_auc`, `average_precision` e `f1`, calibracao de probabilidades e ensembles soft voting.

O notebook `notebooks/LazyPredict_CUDA_Comparison.ipynb` serve como comparacao rapida entre varios classificadores usando LazyPredict.

O notebook `notebooks/Apresentacao_Pipeline_Storytelling.ipynb` e a versao enxuta para demonstracao: ele carrega os CSVs prontos, conta a historia das decisoes e pode carregar `outputs/model_artifacts/presentation_final_model.joblib` quando a celula de exportacao for executada no notebook principal.

## Features Novas

A rodada avancada adiciona features simples sem vazamento:

- `was_previously_contacted`: indica se `pdays != -1`.
- `campaign_log`: `log1p(campaign)`.
- `balance_log_signed`: transformacao logaritmica preservando o sinal do saldo.
- `age_group`: faixas `18-29`, `30-39`, `40-49`, `50-59` e `60+`.

## Diagnostico Com Duration

Tambem existe uma secao diagnostica separada com `duration`. Ela usa a mesma amostra `Balanced` e as mesmas features extras, mas salva o resultado em CSV separado. Esse resultado mostra o teto de performance quando a duracao da chamada e conhecida, mas nao deve ser misturado ao ranking principal.

## Modelos Recomendados

Com os resultados atuais sem `duration`, o melhor equilibrio de F1 veio de `SoftVoting_Cat_LGB`. Para priorizar Recall, `SoftVoting_Cat_LGB_RF` e a opcao mais forte.

A nova secao avancada salva a recomendacao em `outputs/final_model_recommendation_without_duration.csv` depois da execucao.

## Arquivos Gerados

Resultados ja existentes:

- `outputs/all_results.csv`
- `outputs/all_results_with_tuned_lazy_candidates.csv`
- `outputs/tuned_lazy_candidates_results.csv`
- `outputs/tuned_lazy_candidates_threshold_grid.csv`
- `outputs/lazypredict_results_balanced_without_duration.csv`

Novos resultados esperados da rodada avancada:

- `outputs/advanced_tuned_results_without_duration.csv`
- `outputs/advanced_threshold_grid_without_duration.csv`
- `outputs/final_model_recommendation_without_duration.csv`
- `outputs/diagnostic_with_duration_results.csv`

## Como Rodar

Execute primeiro as celulas de preparo do `EDA_Modeling.ipynb`. Em seguida, rode a secao `Advanced Final Candidate Evaluation` no final do notebook. Essa etapa e mais pesada porque testa apenas os candidatos finais com `cv=5`, multiplas metricas e calibracao.
