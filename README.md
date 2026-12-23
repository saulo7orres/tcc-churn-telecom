# Previsão Comparativa de Evasão de Clientes em Telecomunicações

Trabalho de Conclusão de Curso do MBA em Ciência de Dados e Inteligência Artificial (Faculdade Senac Pernambuco — Turma 2025.32.239).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulo7orres/tcc-churn-telecom/blob/main/notebooks/tcc_churn_experimento.ipynb)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://tcc-churn-telecom.streamlit.app/)

## Objetivo
Comparar três modelos supervisionados de classificação (Regressão Logística como *baseline* linear, Árvore de Decisão e Random Forest) na previsão de *customer churn* em telecomunicações, avaliando desempenho em classes desbalanceadas, interpretabilidade nativa, tempo computacional e impacto qualitativo de negócio (falsos negativos vs. falsos positivos).

## Arquitetura em Nuvem
O projeto opera integralmente em nuvem: **GitHub** (versionamento de dados, código e artefatos), **Google Colab** (execução do experimento) e **Streamlit Community Cloud** (interface web interativa para simulação e visualização dos resultados).

## Dados
- **Base:** IBM Telco Customer Churn (`data/Telco-Customer-Churn.csv`, 7.043 registros e 21 variáveis, 26,54% de evasão).
- **Origem:** amostra pública anonimizada disponibilizada pela IBM para fins analíticos, sem dados pessoais identificáveis.

## Estrutura do Repositório
- `data/`: base CSV versionada para reprodutibilidade.
- `notebooks/`: experimento completo executado no Google Colab (`tcc_churn_experimento.ipynb`).
- `models/`: pipelines e modelos treinados serializados em `.pkl` (`pickle`, Scikit-Learn 1.6.1).
- `results/`: tabelas de estatísticas, correlação, métricas e importância de atributos em `.csv`.
- `figures/`: gráficos em alta resolução (300 dpi).
- `docs/`: documentação técnica em PDF.
- `app.py`: aplicação web em Streamlit.
- `requirements.txt`: dependências fixadas para compatibilidade dos arquivos `.pkl`.

## Metodologia
- **Ciclo:** CRISP-DM, *data profiling*, saneamento dos 11 registros em branco em `TotalCharges`, análise exploratória e testes estatísticos (`IQR`, `Z-Score`, `Shapiro–Wilk` e correlação de Pearson).
- **Modelagem:** `Pipeline` do Scikit-Learn (`SimpleImputer`, `OneHotEncoder` e `StandardScaler` apenas na Regressão Logística), divisão estratificada 80/20, validação cruzada *k-fold* estratificada (5 partições) e ajuste de hiperparâmetros (`GridSearchCV` e `RandomizedSearchCV`).
- **Avaliação:** Matriz de Confusão, Acurácia, Precisão, *Recall* (Sensibilidade), Especificidade, F1-Score, AUC-ROC, Log-Loss, relatório de classificação, tempo de treino/inferência e análise de coeficientes / *feature importance*.

## Como Reproduzir

### 1. Experimento no Google Colab
Clique no selo **Open In Colab** acima e execute as células em ordem (**Ambiente de execução → Executar tudo**). O notebook lê o CSV diretamente deste repositório com `random_state=42`.

### 2. Execução local opcional (Streamlit)
Caso deseje rodar localmente, baixe o repositório (**Code → Download ZIP**), extraia a pasta e execute:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

No Windows (PowerShell), troque `source .venv/bin/activate` por `.venv\Scripts\Activate.ps1`.

## Ética, LGPD e Declaração de Uso de IA
O estudo utiliza exclusivamente dados públicos anonimizados, em conformidade com a LGPD. Ferramentas de IA generativa foram utilizadas de forma pontual como apoio à revisão textual e produtividade na codificação, com autoria, conferência integral das fontes e validação dos resultados sob responsabilidade do autor.

## Autor
Saulo Torres de Oliveira Assis — `saulotorres2011@gmail.com`
