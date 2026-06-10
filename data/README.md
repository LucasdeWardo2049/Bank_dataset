# Bank Marketing Dataset

Este diretorio contem a copia local do Bank Marketing Dataset usada no projeto.

- Arquivo principal: `bank_marketing.csv`
- Fonte: variante local do Bank Marketing Dataset, baseada no dataset de marketing bancario da UCI
- Linhas: 11.162
- Colunas originais: 17
- Alvo original: `deposit`
- Alvo padronizado no projeto: `y`, com `yes=1` e `no=0`

## Protocolo de Uso

O protocolo principal do projeto usa apenas a amostra `Balanced` e remove `duration` antes do treino. Esse e o cenario correto para uma previsao pre-contato.

A coluna `duration` fica reservada para uma analise diagnostica separada. Ela mostra o teto de performance quando a duracao da chamada e conhecida, mas nao deve ser usada como resultado principal.

## Features Sem Vazamento

A rodada avancada do notebook cria features derivadas que podem ser conhecidas antes da chamada:

- `was_previously_contacted = pdays != -1`
- `campaign_log = log1p(campaign)`
- `balance_log_signed = sign(balance) * log1p(abs(balance))`
- `age_group` com faixas fixas de idade

Essas features sao usadas tanto no fluxo principal sem `duration` quanto no diagnostico separado com `duration`.
