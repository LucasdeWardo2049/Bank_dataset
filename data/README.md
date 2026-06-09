# Bank Marketing Dataset

Este diretorio contem a copia local do Bank Marketing Dataset usada no projeto.

- Arquivo principal: `bank_marketing.csv`
- Fonte: variante local do Bank Marketing Dataset (UCI), originalmente presente no workspace como `dataset.csv.csv` ou `dataset.csv`
- Linhas: 11.162
- Colunas: 17
- Alvo original: `deposit`
- Alvo padronizado no projeto: `y`, com `yes=1` e `no=0`

Observacao importante: a variavel `duration` representa a duracao da chamada e pode nao estar disponivel antes da conclusao do contato. Por isso, os modelos sao avaliados em dois cenarios:

1. Sem `duration`: cenario operacional principal.
2. Com `duration`: benchmark diagnostico para medir o impacto dessa informacao.
