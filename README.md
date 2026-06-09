# Comparacao entre Machine Learning e Deep Learning para Previsao de Churn Bancario

## Objetivo

Este projeto compara algoritmos tradicionais de Machine Learning com modelos de Deep Learning no problema de prever a adesao de clientes bancarios a um deposito a prazo apos campanhas de marketing telefonico.

Apesar do termo churn aparecer no enunciado, a variavel alvo do Bank Marketing Dataset representa adesao a campanha: `yes` para cliente que aderiu ao deposito e `no` para cliente que nao aderiu.

## Dataset

Foi utilizada a copia local do Bank Marketing Dataset, baseada na base da UCI.

- Arquivo original no workspace: `dataset.csv` ou `dataset.csv.csv`
- Arquivo padronizado do projeto: `data/bank_marketing.csv`
- Registros: 11.162
- Variaveis: 17
- Alvo original: `deposit`
- Alvo modelado: `y`, com `yes=1` e `no=0`
- Distribuicao do alvo: `no=5.873` e `yes=5.289`

A variavel `duration` foi tratada em dois cenarios. O cenario sem `duration` e o principal para uso operacional, pois a duracao da chamada so e conhecida depois do contato. O cenario com `duration` funciona como benchmark diagnostico.

## Metodologia

1. EDA: abertura em formato de relatorio, analise inicial, baseline vs amostra balanceada, distribuicao do alvo, variaveis categoricas, variaveis numericas e correlacao.
2. Pre-processamento: limpeza de duplicados, tratamento de ausentes, `OneHotEncoder`, `StandardScaler` e codificacao do alvo.
3. Pipeline ML: Logistic Regression, Decision Tree, Random Forest, XGBoost e LightGBM com validacao cruzada e GridSearchCV compacto.
4. Deep Neural Network: MLP simples e MLP profunda em PyTorch com Adam, BCEWithLogitsLoss, Dropout, Batch Normalization e Early Stopping.
5. Comparing Models: Accuracy, Precision, Recall, F1, ROC-AUC, matriz de confusao, curva ROC, curva Precision-Recall e graficos comparativos.

## Estrutura

```text
data/
  README.md
  bank_marketing.csv
notebooks/
  EDA_and_Modeling_FINAL.ipynb
src/
  preprocessing.py
  evaluation.py
README.md
requirements.txt
```

Ao executar o notebook unico, sao gerados `outputs/ml_results.csv`, `outputs/dl_results.csv`, `outputs/all_results.csv` e as versoes detalhadas com parametros e metadados.

## Como executar

```powershell
cd C:\Users\azmes\Downloads\Bank_dataset
.\tf_env\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Usar CUDA no Windows

Com a RTX 2060 e o driver NVIDIA 532.09, use o wheel CUDA do PyTorch. Para este projeto nao e necessario ter `nvcc` no PATH, pois o PyTorch ja traz o runtime CUDA no pacote.

```powershell
cd C:\Users\azmes\Downloads\Bank_dataset
.\tf_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
python -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA nao disponivel')"
```

Se o PowerShell bloquear o `Activate.ps1`, libere somente para a sessao atual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\tf_env\Scripts\Activate.ps1
```

Para o notebook de PyTorch, este ambiente Windows exigiu carregar `torch` antes do `ipykernel`. Por isso ha um kernelspec local em `jupyter_data/kernels/torch-preload`.

```powershell
$env:JUPYTER_PATH = (Resolve-Path .\jupyter_data).Path
$env:IPYTHONDIR = (Resolve-Path .\jupyter_data\ipython).Path
python -m nbconvert --to notebook --execute .\notebooks\EDA_and_Modeling_FINAL.ipynb --inplace --ExecutePreprocessor.kernel_name=torch-preload
```

Em ambientes onde PyTorch e Jupyter carregam normalmente, o notebook `EDA_and_Modeling_FINAL.ipynb` tambem pode ser executado pelo kernel Python padrao.

## Resultados

Tempo representa segundos de treinamento e busca de hiperparametros para ML, e segundos de treinamento para DL.

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Tempo |
| ------ | -------- | --------- | ------ | -- | ------- | ----- |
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

## Conclusoes

Os modelos classicos foram mais fortes neste problema tabular. LightGBM apresentou o melhor ROC-AUC nos dois cenarios, tanto com `duration` quanto sem `duration`.

Deep Learning nao superou os algoritmos classicos. As MLPs chegaram perto dos modelos de boosting quando `duration` foi incluida, mas ficaram abaixo de LightGBM e XGBoost. Sem `duration`, as redes neurais tambem ficaram ligeiramente atras dos melhores modelos classicos.

Do ponto de vista de interpretabilidade e custo, Logistic Regression e Decision Tree sao mais simples de explicar, mas perdem desempenho. LightGBM oferece o melhor equilibrio pratico: alta performance, custo baixo neste dataset e possibilidade de interpretacao com importancia de variaveis ou SHAP.

Para o negocio, o modelo sem `duration` deve ser priorizado para selecionar clientes antes da ligacao. O ganho grande do cenario com `duration` mostra que a qualidade e o tempo da conversa sao altamente informativos, mas essa informacao e mais util para analise pos-campanha do que para decisao pre-contato.
