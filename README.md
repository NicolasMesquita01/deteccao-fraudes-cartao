# Detecção de fraudes em cartões de crédito

**Quatro fraudes a mais com um único alarme falso adicional.** Esse foi o efeito de reduzir o limiar do Random Forest de 0,50 para 0,30 no teste. O modelo sinalizou 77 das 56.746 transações. Dessas 77, 72 eram fraudes. Outras 23 fraudes passaram sem alerta.

[Abrir o notebook executado](deteccao_fraudes.ipynb) · [Comparar os 12 resultados de teste](resultados/teste.csv) · [Consultar a base original](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

## Por que a acurácia engana

Das 284.807 transações originais, 492 são fraudes (0,1727%). Aprovar todas as compras daria **99,8273% de acurácia** e deixaria passar todas as fraudes. Por isso, avaliei a classe 1 com três métricas.

- **Recall** mede a parcela de fraudes que o modelo encontrou. Foram 72 de 95 no teste.
- **Precisão** mede a parcela dos alertas que correspondia a fraudes. Foram 72 de 77.
- **F1** é a média harmônica de precisão e recall. Uma queda acentuada em qualquer uma das duas reduz a pontuação.

## Preparação dos dados

Verifiquei as 31 colunas e não encontrei valores ausentes. Removi 1.081 repetições exatas, incluindo 19 registros de fraude, para evitar que cópias idênticas aparecessem em conjuntos diferentes. Como não há identificador de transação, algumas repetições podem representar compras distintas. Após o filtro, restaram 283.726 linhas e 473 fraudes.

Mantive `Time` e os componentes de PCA `V1` a `V28`. Substituí `Amount` por `np.log1p(Amount)` para reduzir o peso dos valores extremos sem excluir compras de valor zero. Separei `Class` dos atributos e usei duas divisões estratificadas com semente 42.

| Conjunto | Transações | Fraudes | Uso |
| --- | ---: | ---: | --- |
| Treino | 170.235 | 284 | Ajuste dos modelos e validação cruzada |
| Validação | 56.745 | 94 | Escolha do modelo e do limiar |
| Teste | 56.746 | 95 | Avaliação final e explicação dos alertas |

Cada `Pipeline` ajustou o `StandardScaler` apenas no respectivo treino. A subamostragem e a sobreamostragem também ficaram restritas ao treino, com aproximadamente dez compras normais para cada fraude.

## Como escolhi o modelo e o limiar

Comparei a regressão logística simples com três variações, um Random Forest com `class_weight='balanced'` e um XGBoost. No XGBoost, o `GridSearchCV` avaliou seis combinações em três divisões estratificadas. A [busca por recall](resultados/busca.csv) selecionou profundidade 3 e peso positivo 598,42, com recall médio de 85,53%.

Para simular uma equipe de revisão com capacidade limitada, adotei uma hipótese de trabalho. Entre as opções com **precisão de pelo menos 70% na validação**, escolhi a de maior recall. A base não informa os custos necessários para definir um corte financeiro ideal.

Na [validação](resultados/validacao.csv), o Random Forest em 0,30 encontrou 81 de 94 fraudes e gerou 10 alarmes falsos. Em 0,50, encontrou 78 e gerou 7 alarmes falsos. Fixei o primeiro corte antes de avaliar o teste.

## Resultados no teste

| Modelo | Limiar | Recall | Precisão | F1 | Fraudes detectadas | Falsos positivos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão logística | 0,50 | 58,95% | 86,15% | 70,00% | 56 | 9 |
| Logística com pesos | 0,50 | 87,37% | 4,98% | 9,43% | 83 | 1.583 |
| Logística com subamostragem | 0,50 | 81,05% | 33,92% | 47,83% | 77 | 150 |
| Logística com sobreamostragem | 0,50 | 81,05% | 41,62% | 55,00% | 77 | 108 |
| Random Forest | 0,50 | 71,58% | 94,44% | 81,44% | 68 | 4 |
| **Random Forest** | **0,30** | **75,79%** | **93,51%** | **83,72%** | **72** | **5** |
| XGBoost | 0,50 | 84,21% | 31,75% | 46,11% | 80 | 172 |
| XGBoost | 0,30 | 85,26% | 18,37% | 30,22% | 81 | 360 |

A regressão com pesos encontrou mais fraudes, mas exigiu 1.666 revisões em 0,50. Entre as duas estratégias de reamostragem, a sobreamostragem reduziu os alarmes falsos em 42 sem perder detecções nesse corte. O Random Forest em 0,30 teve o maior F1 entre as opções testadas.

![Matriz de confusão do Random Forest com 72 fraudes detectadas, 23 perdidas e 5 alarmes falsos](figuras/matriz.png)

O XGBoost superou o Random Forest em área sob a curva ROC (0,9654 contra 0,9423). A curva de precisão e recall mostra outra vantagem da floresta. Sua precisão média (AP) foi de 0,8099, frente a 0,7496 no XGBoost. A [tabela de métricas por modelo](resultados/ranking.csv) inclui as seis variantes.

![Curvas ROC e precisão–recall calculadas no conjunto de teste](figuras/curvas.png)

## O que o SHAP mostrou

Apliquei o TreeSHAP aos 77 alertas da floresta. **V14, V10 e V12** tiveram o maior impacto absoluto médio nesse grupo. Verifiquei em cada alerta se a soma das contribuições com o valor de referência reproduzia o escore do modelo.

![Importância por redução de impureza no treino e impacto SHAP médio nos alertas](figuras/importancia.png)

Comparei a fraude detectada e o falso positivo mais próximos do corte de 0,30. Os índices começam em zero na ordem do CSV original.

- **Fraude no índice 14338.** V4 elevou o escore em 12,93 pontos percentuais. V12 e V10 o reduziram em 6,95 e 6,79 pontos. O escore final de 0,30548 explica por que a mudança de limiar recuperou essa fraude.
- **Compra legítima no índice 114902.** V17 e V12 elevaram o escore em 9,97 e 9,10 pontos. A compra recebeu escore de 0,42095 e gerou um alerta indevido.

![Contribuições positivas e negativas do SHAP nos dois alertas](figuras/shap.png)

O escore da floresta com pesos não foi calibrado como probabilidade real de fraude. A referência do SHAP foi 0,49947. Os componentes de PCA são anônimos, o que impede associá-los a comportamentos específicos do titular. Estão disponíveis a [importância das 30 variáveis](resultados/importancia.csv) e as [contribuições dos dois casos](resultados/shap_casos.csv).

## O que acrescentei à abordagem da aula

Separei validação e teste, conferi as duplicatas e comparei pesos, subamostragem e sobreamostragem. Também levei o Random Forest para o pipeline, medi a quantidade de revisões extras ao mudar o corte e comparei o SHAP da floresta com o do XGBoost nas mesmas compras.

A divisão aleatória não mede a estabilidade em períodos futuros. Com apenas 95 fraudes no teste, cada acerto altera o recall em cerca de 1,05 ponto percentual. O recorte não permite concluir que o desempenho se repetirá em produção.

## Reprodução

No [Google Colab](https://colab.research.google.com/), abra o notebook por upload e execute todas as células em CPU. A primeira leitura usa `pd.read_csv(URL)` com o link público do TensorFlow. Na execução salva, o ambiente local usou uma cópia em cache obtida desse mesmo endereço. O notebook não depende de um caminho local para os dados.

Para reproduzir o ambiente em Python 3.12, use um ambiente virtual com as [dependências do projeto](requirements.txt). Na pasta do repositório, execute os comandos abaixo.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab deteccao_fraudes.ipynb
```

Ao executar todas as células, o notebook recria as figuras e as tabelas em `figuras/` e `resultados/`. A base original fica fora do repositório. As versões das bibliotecas aparecem na primeira saída do notebook.

