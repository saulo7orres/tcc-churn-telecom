from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title='Previsão de Churn em Telecomunicações — TCC',
    page_icon='📡',
    layout='wide'
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_PATH = BASE_DIR / 'models' / 'pacote_streamlit.pkl'
RESULTS_DIR = BASE_DIR / 'results'
FIGURES_DIR = BASE_DIR / 'figures'

NOMES_MODELOS = {
    'Regressao Logistica': 'Regressão Logística',
    'Arvore de Decisao': 'Árvore de Decisão',
    'Random Forest': 'Random Forest'
}

ROTULOS_SIM_NAO = {'No': 'Não', 'Yes': 'Sim'}
ROTULOS_GENERO = {'Female': 'Feminino', 'Male': 'Masculino'}
ROTULOS_MULTI_LINHAS = {
    'No': 'Não',
    'Yes': 'Sim',
    'No phone service': 'Sem serviço telefônico'
}
ROTULOS_INTERNET = {
    'DSL': 'DSL',
    'Fiber optic': 'Fibra óptica',
    'No': 'Sem internet'
}
ROTULOS_SERVICO_NET = {
    'No': 'Não',
    'Yes': 'Sim',
    'No internet service': 'Sem internet'
}
ROTULOS_CONTRATO = {
    'Month-to-month': 'Mensal',
    'One year': 'Anual (1 ano)',
    'Two year': 'Bienal (2 anos)'
}
ROTULOS_PAGAMENTO = {
    'Bank transfer (automatic)': 'Transferência bancária (automática)',
    'Credit card (automatic)': 'Cartão de crédito (automático)',
    'Electronic check': 'Cheque eletrônico',
    'Mailed check': 'Cheque enviado pelo correio'
}

@st.cache_resource
def carregar_pacote():
    with open(MODELS_PATH, 'rb') as arq:
        return pickle.load(arq)

@st.cache_data
def carregar_csv(caminho):
    return pd.read_csv(caminho)

st.title('Previsão Comparativa de Evasão de Clientes em Telecomunicações')
st.caption(
    'TCC — MBA em Ciência de Dados e Inteligência Artificial (Faculdade Senac PE, Turma 2025.32.239) | '
    'Autor: Saulo Torres de Oliveira Assis | Orientador: Prof. Geraldo Gomes da Cruz Júnior'
)

if not MODELS_PATH.exists():
    st.error('Arquivo models/pacote_streamlit.pkl não encontrado no repositório.')
    st.stop()

pacote = carregar_pacote()
modelos = pacote['modelos']
chaves_modelos = list(modelos.keys())
melhor_chave = pacote['melhor_modelo']
idx_padrao = chaves_modelos.index(melhor_chave) if melhor_chave in chaves_modelos else 0
colunas_entrada = pacote['colunas_entrada']

metricas_path = RESULTS_DIR / 'metricas_modelos.csv'
df_metricas = carregar_csv(metricas_path) if metricas_path.exists() else None

with st.sidebar:
    st.header('Configuração da Simulação')
    chave_selecionada = st.selectbox(
        'Modelo em destaque',
        options=chaves_modelos,
        index=idx_padrao,
        format_func=lambda x: NOMES_MODELOS.get(x, x)
    )
    limiar = st.slider(
        'Limiar de decisão (corte)',
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05
    )
    st.divider()
    st.markdown('**Escopo do experimento**')
    st.write('Regressão Logística (*baseline* linear), Árvore de Decisão e Random Forest, treinados na base pública IBM Telco Customer Churn (7.043 registros; 26,54% de evasão).')
    st.write('**Repositório:** [saulo7orres/tcc-churn-telecom](https://github.com/saulo7orres/tcc-churn-telecom)')

aba_sim, aba_comp, aba_eda = st.tabs([
    'Simulador de Evasão',
    'Comparativo de Modelos',
    'Análise Exploratória e Estatística'
])

with aba_sim:
    st.subheader('Simule o perfil de um cliente')
    st.write('Ajuste as variáveis abaixo para estimar a probabilidade de cancelamento (*churn*) nos três modelos comparados.')

    with st.form('form_cliente'):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown('**Perfil e Contrato**')
            gender = st.selectbox('Gênero', ['Female', 'Male'], format_func=lambda x: ROTULOS_GENERO[x])
            senior = st.selectbox('Idoso (65+ anos)', ['No', 'Yes'], format_func=lambda x: ROTULOS_SIM_NAO[x])
            partner = st.selectbox('Possui cônjuge/parceiro(a)', ['No', 'Yes'], format_func=lambda x: ROTULOS_SIM_NAO[x])
            dependents = st.selectbox('Possui dependentes', ['No', 'Yes'], format_func=lambda x: ROTULOS_SIM_NAO[x])
            contract = st.selectbox('Tipo de contrato', ['Month-to-month', 'One year', 'Two year'], format_func=lambda x: ROTULOS_CONTRATO[x])
            paperless = st.selectbox('Fatura digital', ['Yes', 'No'], format_func=lambda x: ROTULOS_SIM_NAO[x])
            payment = st.selectbox(
                'Método de pagamento',
                ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
                format_func=lambda x: ROTULOS_PAGAMENTO[x]
            )

        with c2:
            st.markdown('**Serviços de Telefonia e Internet**')
            phone = st.selectbox('Serviço de telefonia', ['Yes', 'No'], format_func=lambda x: ROTULOS_SIM_NAO[x])
            multiple = st.selectbox('Múltiplas linhas', ['No', 'Yes', 'No phone service'], format_func=lambda x: ROTULOS_MULTI_LINHAS[x])
            internet = st.selectbox('Tipo de internet', ['Fiber optic', 'DSL', 'No'], format_func=lambda x: ROTULOS_INTERNET[x])
            online_sec = st.selectbox('Segurança online', ['No', 'Yes', 'No internet service'], format_func=lambda x: ROTULOS_SERVICO_NET[x])
            online_bkp = st.selectbox('Backup online', ['No', 'Yes', 'No internet service'], format_func=lambda x: ROTULOS_SERVICO_NET[x])
            device_prot = st.selectbox('Proteção de dispositivo', ['No', 'Yes', 'No internet service'], format_func=lambda x: ROTULOS_SERVICO_NET[x])
            tech_sup = st.selectbox('Suporte técnico', ['No', 'Yes', 'No internet service'], format_func=lambda x: ROTULOS_SERVICO_NET[x])

        with c3:
            st.markdown('**Entretenimento e Cobrança**')
            streaming_tv = st.selectbox('Streaming de TV', ['No', 'Yes', 'No internet service'], format_func=lambda x: ROTULOS_SERVICO_NET[x])
            streaming_mov = st.selectbox('Streaming de filmes', ['No', 'Yes', 'No internet service'], format_func=lambda x: ROTULOS_SERVICO_NET[x])
            tenure = st.slider('Tempo de permanência (meses)', min_value=0, max_value=72, value=12, step=1)
            monthly = st.number_input('Cobrança mensal (US$)', min_value=18.25, max_value=118.75, value=70.35, step=1.0)
            calcular_total = st.checkbox('Estimar cobrança total como meses × mensalidade', value=True)
            total_manual = st.number_input('Cobrança total manual (US$)', min_value=0.0, max_value=10000.0, value=float(pacote['medianas_numericas']['TotalCharges']), step=10.0)

        enviar = st.form_submit_button('Prever Risco de Evasão', type='primary', use_container_width=True)

    ajustou_dependencias = False
    if phone == 'No' and multiple != 'No phone service':
        multiple = 'No phone service'
        ajustou_dependencias = True
    elif phone == 'Yes' and multiple == 'No phone service':
        multiple = 'No'
        ajustou_dependencias = True

    if internet == 'No':
        if any(v != 'No internet service' for v in [online_sec, online_bkp, device_prot, tech_sup, streaming_tv, streaming_mov]):
            ajustou_dependencias = True
        online_sec = 'No internet service'
        online_bkp = 'No internet service'
        device_prot = 'No internet service'
        tech_sup = 'No internet service'
        streaming_tv = 'No internet service'
        streaming_mov = 'No internet service'
    else:
        if online_sec == 'No internet service':
            online_sec = 'No'
            ajustou_dependencias = True
        if online_bkp == 'No internet service':
            online_bkp = 'No'
            ajustou_dependencias = True
        if device_prot == 'No internet service':
            device_prot = 'No'
            ajustou_dependencias = True
        if tech_sup == 'No internet service':
            tech_sup = 'No'
            ajustou_dependencias = True
        if streaming_tv == 'No internet service':
            streaming_tv = 'No'
            ajustou_dependencias = True
        if streaming_mov == 'No internet service':
            streaming_mov = 'No'
            ajustou_dependencias = True

    total_final = float(tenure * monthly) if calcular_total else float(total_manual)

    if enviar:
        registro = {
            'gender': gender,
            'SeniorCitizen': senior,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': int(tenure),
            'PhoneService': phone,
            'MultipleLines': multiple,
            'InternetService': internet,
            'OnlineSecurity': online_sec,
            'OnlineBackup': online_bkp,
            'DeviceProtection': device_prot,
            'TechSupport': tech_sup,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_mov,
            'Contract': contract,
            'PaperlessBilling': paperless,
            'PaymentMethod': payment,
            'MonthlyCharges': float(monthly),
            'TotalCharges': total_final
        }
        entrada = pd.DataFrame([registro])[colunas_entrada]

        prob_sel = float(modelos[chave_selecionada].predict_proba(entrada)[0, 1])
        classe_sel = 1 if prob_sel >= limiar else 0

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric('Modelo em destaque', NOMES_MODELOS.get(chave_selecionada, chave_selecionada))
        m2.metric('Probabilidade de Churn', f'{prob_sel * 100:.1f}%')
        m3.metric('Classificação', 'Risco de Evasão (Sim)' if classe_sel == 1 else 'Cliente Retido (Não)')
        st.progress(min(max(prob_sel, 0.0), 1.0))

        if classe_sel == 1:
            st.warning(f'Probabilidade ({prob_sel * 100:.1f}%) acima ou igual ao limiar ({limiar * 100:.0f}%). Perfil candidato a ação preventiva de retenção.')
        else:
            st.success(f'Probabilidade ({prob_sel * 100:.1f}%) abaixo do limiar ({limiar * 100:.0f}%). Perfil classificado como baixa propensão imediata ao cancelamento.')

        st.markdown('**Comparação lado a lado para este mesmo cliente**')
        linhas_comp = []
        for k, mdl in modelos.items():
            p = float(mdl.predict_proba(entrada)[0, 1])
            linhas_comp.append({
                'Modelo': NOMES_MODELOS.get(k, k),
                'Probabilidade de Churn (%)': round(p * 100, 2),
                'Classificação no limiar': 'Sim (Evasão)' if p >= limiar else 'Não (Ativo)'
            })
        st.dataframe(pd.DataFrame(linhas_comp), hide_index=True, use_container_width=True)

        if calcular_total:
            st.caption(f'Cobrança total estimada enviada ao modelo: US$ {total_final:,.2f}.')
        if ajustou_dependencias:
            st.caption('Campos dependentes de telefonia ou internet foram ajustados automaticamente após o envio para manter consistência cadastral.')

with aba_comp:
    st.subheader('Desempenho comparativo no conjunto de teste (1.409 clientes; limiar 0,50)')
    if df_metricas is not None:
        tabela = df_metricas.copy()
        tabela['Modelo'] = tabela['Modelo'].map(lambda x: NOMES_MODELOS.get(x, x))
        colunas_exibir = [
            'Modelo', 'AUC_ROC_CV', 'Acuracia', 'Precisao', 'Recall_Sensibilidade',
            'Especificidade', 'F1_Score', 'AUC_ROC_Teste', 'Log_Loss',
            'VP', 'VN', 'FP', 'FN', 'Tempo_Treino_s', 'Tempo_Inferencia_s'
        ]
        st.dataframe(
            tabela[colunas_exibir].rename(columns={
                'AUC_ROC_CV': 'AUC-ROC (CV)',
                'Acuracia': 'Acurácia',
                'Precisao': 'Precisão',
                'Recall_Sensibilidade': 'Recall',
                'F1_Score': 'F1-Score',
                'AUC_ROC_Teste': 'AUC-ROC (Teste)',
                'Log_Loss': 'Log-Loss',
                'Tempo_Treino_s': 'Treino (s)',
                'Tempo_Inferencia_s': 'Inferência (s)'
            }),
            hide_index=True,
            use_container_width=True
        )
        st.info(
            'Leitura de negócio (FN vs. FP): o Random Forest alcança a maior AUC-ROC (0,8444) e menor Log-Loss (0,4167), '
            'mas deixa passar 186 cancelamentos (FN). Já a Regressão Logística (AUC-ROC 0,8411) entrega o maior F1-Score (0,6040), '
            'maior acurácia (80,55%), 21 falsos negativos a menos (165), treino muito mais rápido e arquivo .pkl cerca de 1.919 vezes menor.'
        )

    roc_img = FIGURES_DIR / '03_curvas_roc.png'
    cm_img = FIGURES_DIR / '04_matrizes_confusao.png'
    imp_img = FIGURES_DIR / '05_interpretabilidade_modelos.png'

    if roc_img.exists():
        st.markdown('**Curvas ROC — Conjunto de Teste**')
        st.image(str(roc_img), use_container_width=True)
    if cm_img.exists():
        st.markdown('**Matrizes de Confusão — Limiar 0,50**')
        st.image(str(cm_img), use_container_width=True)
    if imp_img.exists():
        st.markdown('**Interpretabilidade Nativa — Coeficientes vs. Importância Relativa**')
        st.image(str(imp_img), use_container_width=True)
        st.caption(
            'Nota sobre multicolinearidade: na Regressão Logística, MonthlyCharges aparece com coeficiente negativo (-2,0227) '
            'apesar da correlação de Pearson positiva (+0,1934), efeito esperado da colinearidade com o tipo de internet.'
        )

with aba_eda:
    st.subheader('Perfil estatístico e análise exploratória da base (7.043 clientes)')
    est_path = RESULTS_DIR / 'estatistica_numericas.csv'
    corr_path = RESULTS_DIR / 'correlacao_pearson.csv'
    eda_img = FIGURES_DIR / '01_eda_churn_contrato.png'
    box_img = FIGURES_DIR / '02_boxplots_numericas.png'

    if est_path.exists():
        st.markdown('**Resumo estatístico, outliers e normalidade (Shapiro–Wilk)**')
        st.dataframe(carregar_csv(est_path), hide_index=True, use_container_width=True)
    if corr_path.exists():
        st.markdown('**Matriz de correlação de Pearson (associação linear, não implica causalidade)**')
        df_corr = carregar_csv(corr_path).rename(columns={'Unnamed: 0': 'Variável'})
        st.dataframe(df_corr, hide_index=True, use_container_width=True)
    if eda_img.exists():
        st.markdown('**Distribuição de Churn e Taxa por Tipo de Contrato**')
        st.image(str(eda_img), use_container_width=True)
    if box_img.exists():
        st.markdown('**Distribuição das Variáveis Numéricas por Status de Churn**')
        st.image(str(box_img), use_container_width=True)

st.divider()
st.caption(
    'Dados públicos anonimizados (IBM Telco Customer Churn, sem dados pessoais identificáveis — LGPD). '
    'Limitações: amostra estática sem datas contratuais nem custos reais de retenção/margem.'
)
