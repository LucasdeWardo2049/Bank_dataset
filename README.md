# Bank Marketing Conversion Prediction

Projeto end-to-end de Machine Learning/MLOps para prever quais clientes tem maior chance de aderir a um deposito a prazo em uma campanha bancaria.

Este projeto nao e churn. Churn mede cancelamento ou abandono; aqui o alvo e conversao/adesao a uma oferta bancaria.

## Resultado Principal

O protocolo operacional usa:

- amostra `Balanced`;
- split treino/teste 70/30;
- `stratify=y`;
- `random_state=42`;
- remocao de `duration`;
- features extras sem vazamento;
- threshold escolhido por metrica/custo.

`duration` foi removida porque representa a duracao da chamada e so e conhecida depois do contato. Usar essa coluna antes da ligacao causaria vazamento de dados.

Modelo final atual:

| Campo | Valor |
| --- | --- |
| Modelo | `CatBoostClassifier` |
| Calibrated | `True` |
| Scoring | `f1` |
| Threshold Strategy | `best_f1` |
| Threshold | `0.390` |
| Accuracy | `0.7045` |
| Precision | `0.6812` |
| Recall | `0.7687` |
| F1 | `0.7223` |
| ROC-AUC | `0.7889` |
| Average Precision | `0.8061` |

O diagnostico com `duration` atingiu F1 maior com `SoftVoting_Cat_LGB`, mas nao e usado em producao porque inclui vazamento de informacao. Ele fica documentado apenas como teto diagnostico.

## Estrutura do Projeto

```text
bank-marketing-cloud-run-mlops/
├── README.md
├── requirements.txt
├── requirements-api.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── data/
│   ├── raw/bank_marketing.csv
│   └── processed/bank_marketing_processed.csv
├── notebooks/
│   ├── EDA_Modeling.ipynb
│   ├── LazyPredict_CUDA_Comparison.ipynb
│   └── Apresentacao_Pipeline.ipynb
├── outputs/
│   ├── advanced_tuned_results_without_duration.csv
│   ├── advanced_threshold_grid_without_duration.csv
│   ├── final_model_recommendation_without_duration.csv
│   ├── diagnostic_with_duration_results.csv
│   ├── all_results_with_tuned_lazy_candidates.csv
│   └── model_artifacts/presentation_final_model.joblib
├── models/
│   ├── best_model.joblib
│   ├── feature_columns.json
│   ├── threshold.json
│   └── model_metadata.json
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── save_model.py
│   └── app/
│       ├── main.py
│       ├── schemas.py
│       ├── predict.py
│       └── ui.py
├── tests/
├── infra/gcp/
└── .github/workflows/
```

Responsabilidades:

- `data/`: dados brutos e processados.
- `notebooks/`: exploracao, tuning e apresentacao.
- `outputs/`: resultados experimentais e artefato original exportado pelo notebook.
- `models/`: artefato e metadados usados pelo deploy.
- `src/app/`: FastAPI, inferencia e Gradio UI.
- `tests/`: testes de preprocessamento, predicao e API.
- `infra/gcp/`: notas e manifests para Google Cloud.
- `.github/workflows/`: CI e deploy no Cloud Run.

`requirements.txt` mantem dependencias de notebooks e experimentos. `requirements-api.txt` e usado pelo Docker/CI para um container menor e mais rapido.

## Organizacao Do Codigo

A camada de serving foi separada por responsabilidade:

- `src/app/config.py`: paths, constantes e colunas operacionais.
- `src/app/model_artifact.py`: carregamento e validacao do `.joblib`.
- `src/app/features.py`: normalizacao, feature engineering e alinhamento de colunas.
- `src/app/inference.py`: servico de predicao, `predict_proba` e threshold.
- `src/app/main.py`: endpoints FastAPI e health check.
- `src/app/ui.py`: interface Gradio.
- `src/app/predict.py`: reexports de compatibilidade para imports antigos.

## Fluxo de Execucao Local

Instalar dependencias:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Para rodar apenas API, UI e testes:

```bash
pip install -r requirements-api.txt
```

Regenerar arquivos de `models/` a partir do artefato do notebook:

```bash
python -m src.save_model
```

Rodar API local:

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8080
```

Testar health check:

```bash
curl http://localhost:8080/
```

Testar predicao:

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 41,
    "job": "technician",
    "marital": "married",
    "education": "secondary",
    "default": "no",
    "balance": 1270,
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "day": 5,
    "month": "may",
    "campaign": 1,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown"
  }'
```

Abrir UI:

```text
http://localhost:8080/ui
```

Rodar testes:

```bash
pytest -q
```

## Como a Inferencia Funciona

A API carrega o artefato uma unica vez por processo com cache em `src/app/inference.py`.

Ordem de carregamento:

1. variavel `MODEL_ARTIFACT_PATH`, se definida;
2. `models/best_model.joblib`;
3. `outputs/model_artifacts/presentation_final_model.joblib`.

O artefato contem:

- modelo `CatBoostClassifier` calibrado;
- `feature_columns` usadas no treino;
- `threshold=0.390`;
- metadados da recomendacao final.

Durante uma predicao:

1. a entrada e validada com Pydantic;
2. `duration` e ignorada/removida;
3. features sem vazamento sao criadas;
4. dummies sao alinhadas com `feature_columns`;
5. colunas ausentes sao preenchidas com `0`;
6. colunas extras sao ignoradas;
7. `predict_proba` calcula a probabilidade positiva;
8. o threshold `0.390` define a classe final.

## API

`GET /` retorna:

- status;
- nome do projeto;
- nome do modelo;
- tipo do artefato;
- threshold usado;
- metrica principal;
- indicacao de que `duration` foi removida.

`POST /predict` retorna:

- probabilidade da classe positiva;
- threshold usado;
- classe prevista numerica;
- label textual `yes` ou `no`;
- explicacao simples da previsao.

`/ui` abre a interface Gradio no mesmo app FastAPI.

## Docker

Build local:

```bash
docker build -t bank-marketing-api .
```

Run local:

```bash
docker run --rm -p 8080:8080 -e PORT=8080 bank-marketing-api
```

O container usa:

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port ${PORT:-8080}
```

## Google Cloud Run

Variaveis usadas:

```bash
export GCP_PROJECT_ID="seu-projeto"
export GCP_REGION="us-central1"
export GCP_SERVICE_NAME="bank-marketing-api"
export GAR_LOCATION="us-central1"
export GAR_REPOSITORY="bank-marketing"
```

Habilitar APIs:

```bash
gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
```

Criar Artifact Registry:

```bash
gcloud artifacts repositories create "$GAR_REPOSITORY" \
  --repository-format=docker \
  --location="$GAR_LOCATION" \
  --description="Bank marketing prediction images"
```

Build e push:

```bash
IMAGE_URI="$GAR_LOCATION-docker.pkg.dev/$GCP_PROJECT_ID/$GAR_REPOSITORY/$GCP_SERVICE_NAME:latest"
gcloud auth configure-docker "$GAR_LOCATION-docker.pkg.dev"
docker build -t "$IMAGE_URI" .
docker push "$IMAGE_URI"
```

Deploy:

```bash
gcloud run deploy "$GCP_SERVICE_NAME" \
  --image "$IMAGE_URI" \
  --project "$GCP_PROJECT_ID" \
  --region "$GCP_REGION" \
  --platform managed \
  --allow-unauthenticated \
  --port 8080 \
  --cpu 1 \
  --memory 1Gi \
  --min-instances 0 \
  --max-instances 2
```

Ver logs:

```bash
gcloud run services logs read "$GCP_SERVICE_NAME" \
  --project "$GCP_PROJECT_ID" \
  --region "$GCP_REGION" \
  --limit 100
```

## GitHub Actions

Secrets/variables necessarios:

- `GCP_PROJECT_ID`
- `GCP_REGION`
- `GCP_SERVICE_NAME`
- `GAR_LOCATION`
- `GAR_REPOSITORY`
- `GCP_SERVICE_ACCOUNT_KEY`

O workflow `ci.yml` instala dependencias, valida importacao da API, testa `/` e executa `pytest`.

O workflow `deploy-cloud-run.yml` autentica no Google Cloud, faz build/push da imagem no Artifact Registry e deploy no Cloud Run.

## Controle de Custos

Para reduzir risco de cobranca:

- usar `min-instances=0`;
- limitar `max-instances`;
- usar `1 CPU` e `1Gi` de memoria;
- apagar imagens antigas do Artifact Registry;
- remover o servico Cloud Run depois da demo;
- configurar Budget Alert no Google Cloud Billing;
- evitar Cloud SQL, GKE, NAT Gateway e Load Balancer externo.

Teardown:

```bash
gcloud run services delete "$GCP_SERVICE_NAME" \
  --project "$GCP_PROJECT_ID" \
  --region "$GCP_REGION" \
  --quiet

gcloud artifacts repositories delete "$GAR_REPOSITORY" \
  --project "$GCP_PROJECT_ID" \
  --location "$GAR_LOCATION" \
  --quiet
```

## Plano de Migracao Notebook Para Scripts

1. `preprocessing.py`: carga, limpeza, target `y`, split e features base.
2. `train.py`: migrar balanceamento, tuning final com `cv=5`, calibracao e selecao de threshold.
3. `evaluate.py`: consolidar metricas e recomendacoes.
4. `save_model.py`: exportar artefato final para `models/`.
5. `src/app/features.py`: preparar features para inferencia sem vazamento.
6. `src/app/inference.py`: carregar modelo uma vez e aplicar `predict_proba` + threshold.
7. `src/app/main.py`: API e health check.
8. `src/app/ui.py`: UI Gradio para demonstracao.
9. `tests/`: garantir estabilidade antes do deploy.

O deploy nunca retreina modelo. Ele apenas carrega o artefato final salvo.
