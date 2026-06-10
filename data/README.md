# Data

Estrutura de dados do projeto Bank Marketing Conversion Prediction.

```text
data/
├── raw/
│   └── bank_marketing.csv
└── processed/
    └── bank_marketing_processed.csv
```

## Raw

`data/raw/bank_marketing.csv` contem o CSV original usado no projeto.

- Alvo original: `deposit`
- Classes: `yes` e `no`
- Observacao: nomes de colunas e valores textuais podem vir com espacos; o preprocessamento normaliza isso.

## Processed

`data/processed/bank_marketing_processed.csv` contem a versao limpa e padronizada:

- colunas sem espacos;
- textos normalizados;
- alvo padronizado para `y`;
- `yes = 1`;
- `no = 0`.

O modelo operacional remove `duration` antes do treino e da inferencia para evitar vazamento de dados.
