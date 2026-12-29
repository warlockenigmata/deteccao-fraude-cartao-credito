# Detecção de Fraude em Cartão de Crédito

Neste projeto, construí um pipeline em Python para detectar transações fraudulentas em um dataset real de cartões de crédito. O objetivo principal não foi só treinar modelos, mas lidar com um problema bem comum no mundo real: **dados extremamente desbalanceados**, onde a acurácia deixa de fazer sentido.

## O problema

Na base utilizada, **99,83%** das transações são normais e apenas **0,17%** são fraudes (`Class = 1`). Se eu criasse um modelo bobo que respondesse "normal" para tudo, ele acertaria 99,8% das vezes e mesmo assim não pegaria nenhuma fraude.

Por isso, foquei nas métricas da classe de fraude:
- **Recall**: das fraudes que realmente aconteceram, quantas eu consegui detectar.
- **Precisão**: das que o modelo acusou como fraude, quantas eram fraude de verdade.
- **F1-Score**: o equilíbrio entre as duas.
- **Curva Precisão-Recall (PR-AUC)**: mais útil que a ROC aqui, justamente porque olha direto para a classe rara.

## Dados e preparação

A base tem o tempo da transação (`Time`), o valor (`Amount`), 28 colunas anonimizadas por PCA (`V1` a `V28`) e o alvo (`Class`). 

Como o arquivo CSV passa de 100 MB, ele não está no repositório. O notebook lê os dados direto do link no início da execução:
`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

O que fiz antes de treinar:
- Criei uma coluna `Amount_log` com `np.log1p` para diminuir a distorção causada por compras muito altas.
- Separei treino (80%) e teste (20%) usando `stratify=y` para garantir a mesma proporção de fraudes nos dois lados.
- Coloquei o `StandardScaler` dentro de um `Pipeline` do `scikit-learn` para não vazar informação do teste para o treino.

## Comparação dos modelos

Testei três abordagens dando mais peso às fraudes (`class_weight='balanced'` e `scale_pos_weight`):

| Modelo | Precisão (1) | Recall (1) | F1-Score (1) | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística (baseline) | [0.XX] | [0.XX] | [0.XX] | [0.XX] | [0.XX] |
| Random Forest | [0.XX] | [0.XX] | [0.XX] | [0.XX] | [0.XX] |
| XGBoost | [0.XX] | [0.XX] | [0.XX] | [0.XX] | [0.XX] |

*(Troque pelos números exatos que saírem no seu Colab.)*

## Limiar de decisão e SHAP

Por padrão, os modelos classificam como fraude quando a probabilidade passa de `0.5`. Baixei esse corte para **`0.3`** para priorizar a captura de mais fraudes reais — o que aumenta o **Recall**, aceitando em troca um pouco mais de falsos positivos (queda esperada na **Precisão**).

Para entender o porquê das decisões e não ficar com uma caixa-preta, rodei o **SHAP** (`TreeExplainer`) no XGBoost sobre uma amostra do conjunto de teste. As variáveis que mais pesaram para empurrar uma transação para fraude foram **[coloque as principais aqui, ex: V14, V12 e V10]**.

## O que mudei em relação à aula

Além do fluxo base da aula, eu:
- [Ex: coloquei o Random Forest dentro do Pipeline junto com o scaler e o ajuste de limiar.]
- [Ex: usei `StratifiedKFold` no `GridSearchCV` otimizando direto pelo `recall`.]
- [Ex: plotei as curvas ROC e Precisão-Recall lado a lado para facilitar a comparação.]

## Como rodar

1. Abra o `deteccao_fraude.ipynb` no Google Colab (ou Jupyter local).
2. Instale `xgboost` e `shap` na primeira célula.
3. Rode tudo em sequência — o dataset será carregado automaticamente pelo link.

### Arquivos
- `deteccao_fraude.ipynb`: código completo com as tabelas, métricas e gráficos já salvos nas saídas.
- `README.md`: este resumo do projeto.
