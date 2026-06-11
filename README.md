# Bank Marketing Conversion Prediction

Projeto de classificacao para prever se um cliente deve aderir a um deposito a prazo em uma campanha bancaria.

## Fluxo Atual

O projeto usa um unico notebook:

- `notebooks/EDA_Modeling.ipynb`

O notebook segue a estrutura do arquivo de referencia `EDA_and_Modeling_FINAL.ipynb`, com ajustes minimos para rodar localmente:

- carrega somente `data/raw/bank_marketing.csv`;
- normaliza nomes de colunas e textos com espacos;
- executa EDA categorica e numerica;
- remove `duration` antes da modelagem;
- aplica one-hot encoding como no notebook original;
- cria `pdays2` e `depositNew`;
- treina os algoritmos do notebook de referencia e adiciona um DNN em PyTorch para comparacao;
- compara Precision, Recall, F1 e Cohen Kappa por validacao cruzada;
- infere um threshold operacional para o melhor modelo no contexto de marketing bancario;
- salva em `models/best_model.joblib` o melhor modelo por F1 quando a ultima celula for executada.

## Algoritmos

O notebook mantem os algoritmos do notebook original e adiciona um DNN em PyTorch:

- Logistic Regression
- Random Forest
- Naive Bayes
- Stochastic Gradient Descent Classifier
- KNN
- Decision Tree
- Perceptron
- Gradient Boosting Classifier
- XGBoost Classifier
- DNN em PyTorch com 1 camada de entrada, 2 camadas ocultas e 1 camada de saida

## Estrutura

```text
Bank_dataset/
|-- README.md
|-- requirements.txt
|-- requirements-api.txt
|-- data/
|   |-- README.md
|   `-- raw/
|       `-- bank_marketing.csv
|-- notebooks/
|   `-- EDA_Modeling.ipynb
|-- models/
|-- src/
|   `-- app/
`-- tests/
```

## Como Recriar

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Depois execute `notebooks/EDA_Modeling.ipynb` do inicio ao fim. O notebook esta salvo sem outputs e sem execucoes antigas.

A ultima celula cria:

```text
models/best_model.joblib
```

## API

Depois de gerar `models/best_model.joblib` pelo notebook:

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8080
```

Health check:

```bash
curl http://localhost:8080/
```

O retorno deve mostrar o artefato carregado, o modelo selecionado pelo notebook, a quantidade de features e o threshold. Se voce gerar `models/best_model.joblib` com a API ainda aberta, recarregue o artefato sem reiniciar:

```bash
curl -X POST http://localhost:8080/reload-model
```

A interface manual fica em:

```text
http://localhost:8080/ui
```

Predicao:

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

## Docker

Depois de gerar `models/best_model.joblib`:

```bash
docker build -t bank-marketing-api .
docker run --rm -p 8080:8080 --name bank-marketing-api bank-marketing-api
```

Se voce recriar `models/best_model.joblib` depois do build, faca um novo `docker build`, porque o Dockerfile copia a pasta `models/` para dentro da imagem.

## Testes

Depois de gerar o artefato:

```bash
pytest -q
```

Os testes da API dependem de `models/best_model.joblib`, que e criado apenas quando o notebook e executado.
