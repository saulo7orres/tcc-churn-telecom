# Previsão Comparativa de Evasão de Clientes em Telecomunicações

Trabalho de Conclusão de Curso do MBA em Ciência de Dados e Inteligência Artificial (Faculdade Senac Pernambuco, Turma 2025.32.239).

[![Experimento no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulo7orres/tcc-churn-telecom/blob/main/notebooks/tcc_churn_experimento.ipynb)
[![Auditoria EDA no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulo7orres/tcc-churn-telecom/blob/main/notebooks/auditoria_eda.ipynb)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tcc-churn-telecom.streamlit.app/)

## Objetivo
Comparar três modelos supervisionados de classificação (Regressão Logística como *baseline* linear, Árvore de Decisão e Random Forest) na previsão de *customer churn* em telecomunicações, avaliando desempenho em classes desbalanceadas, interpretabilidade nativa, tempo computacional e impacto qualitativo de negócio (falsos negativos vs. falsos positivos).

## Arquitetura em Nuvem
O projeto opera integralmente em nuvem: **GitHub** (versionamento de dados, código e artefatos), **Google Colab** (execução do experimento e auditoria exploratória) e **Streamlit Community Cloud** (interface web interativa em Python 3.12.16 para simulação e visualização dos resultados).

## Dados
- **Base:** IBM Telco Customer Churn (`data/Telco-Customer-Churn.csv`, 7.043 registros e 21 colunas, 26,54% de evasão).
- **Origem:** amostra pública anonimizada disponibilizada pela IBM para fins analíticos, sem dados pessoais identificáveis.

## Estrutura do Repositório
- `data/`: base CSV versionada para reprodutibilidade (`Telco-Customer-Churn.csv`).
- `notebooks/`:
  - `tcc_churn_experimento.ipynb`: experimento completo executado no Google Colab (saneamento, testes, modelagem, avaliação, figuras e serialização).
  - `auditoria_eda.ipynb`: auditoria exploratória complementar (verificação de `tenure == 0` nos 11 brancos, split 80/20, taxas por categoria, medianas por `Churn`, outliers internos em `Churn = Yes` e tabelas cruzadas).
- `models/`: pipelines e modelos treinados serializados em `.pkl` (`pickle`, Scikit-Learn 1.6.1 e NumPy 2.x).
- `results/`: tabelas de estatísticas, correlação, métricas e importância de atributos em `.csv`.
- `figures/`: gráficos em alta resolução (300 dpi).
- `docs/`: artigo final (`Artigo_TCC_Churn_Telecom_Saulo_Torres.pdf`), proposta executiva da 1ª PA (`Proposta_Executiva_1PA_Saulo_Torres.pdf`) e apresentação da 1ª PA (`Apresentacao_1PA_Saulo_Torres.pdf`).
- `app.py`: aplicação web em Streamlit.
- `requirements.txt`: dependências fixadas (`scikit-learn==1.6.1` e `numpy>=2.0,<3.0`) para compatibilidade dos arquivos `.pkl`.

## Metodologia
- **Ciclo:** CRISP-DM, *data profiling*, saneamento dos 11 registros em branco em `TotalCharges`, análise exploratória e testes estatísticos (`IQR`, `Z-Score`, Shapiro e Wilk e correlação de Pearson).
- **Modelagem:** `Pipeline` do Scikit-Learn (`SimpleImputer`, `OneHotEncoder` e `StandardScaler` apenas na Regressão Logística), divisão estratificada 80/20, validação cruzada *k-fold* estratificada (5 partições) e ajuste de hiperparâmetros (`GridSearchCV` e `RandomizedSearchCV`).
- **Avaliação:** Matriz de Confusão, Acurácia, Precisão, *Recall* (Sensibilidade), Especificidade, F1-Score, AUC-ROC, Log-Loss, relatório de classificação, tempo de treino/inferência e análise de coeficientes e *feature importance*.

## Como Reproduzir

### 1. Notebooks no Google Colab
Clique nos selos acima para abrir `tcc_churn_experimento.ipynb` ou `auditoria_eda.ipynb` e execute as células em ordem (**Ambiente de execução -> Executar tudo**). Ambos leem o CSV diretamente deste repositório com `random_state=42`.

### 2. Execução local opcional (Streamlit)
Utilize **Python 3.12** para evitar erro de compilação do `scikit-learn==1.6.1` em versões mais recentes (como Python 3.14). Baixe o repositório (**Code -> Download ZIP**), extraia a pasta e execute:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

No Windows (PowerShell), troque `source .venv/bin/activate` por `.venv\Scripts\Activate.ps1` e `python3.12` por `py -3.12` se necessário.

## Ética, LGPD e Declaração de Uso de IA
O estudo utiliza exclusivamente dados públicos anonimizados, em conformidade com a LGPD (Lei nº 13.709/2018). Ferramentas de IA generativa foram utilizadas de forma pontual como apoio à revisão textual e produtividade na codificação, com autoria, conferência integral das fontes e validação dos resultados sob responsabilidade do autor.

## Autor
Saulo Torres de Oliveira Assis | `saulotorres2011@gmail.com`
