import pandas as pd
import streamlit as st

from joblib import load

from notebooks.src.config import DADOS_TRATADOS, MODELO_FINAL

st.set_page_config(
    layout="wide",  # Expande para o tamanho total da tela
    initial_sidebar_state="auto" # Opcional: auto, expanded, collapsed
)

# usando decoradores para salvar em memória cache o resultado das funções, para que não recarreguem do zero toda vez
@st.cache_data
def carregar_dados():
    '''Carrega os dados tratados.'''
    return pd.read_parquet(DADOS_TRATADOS)

@st.cache_resource
def carregar_modelo():
    '''Carrega o modelo de machine learning treinado.'''
    return load(MODELO_FINAL)

df = carregar_dados() 
modelo = carregar_modelo()

nivel_educacional_texto = {
    1: "Below college",
    2: "College",
    3: "Bachelor",
    4: "Master",
    5: "PhD",
    
}

nivel_satisfacao_texto = {
    1: "Low",
    2: "Medium",
    3: "High",
    4: "Very High",
}

nivel_vida_trabalho_texto = {
    1: "Bad",
    2: "Good",
    3: "Better",
    4: "Best",
}

# colunas associadas a textos
generos = sorted(df["Gender"].unique())
departamentos = sorted(df["Department"].unique())
viagem_negocios = sorted(df["BusinessTravel"].unique())
hora_extra = sorted(df["OverTime"].unique())
satisfacao_trabalho = sorted(df["JobSatisfaction"].unique())
satisfacao_colegas = sorted(df["RelationshipSatisfaction"].unique())
satisfacao_ambiente = sorted(df["EnvironmentSatisfaction"].unique())
vida_trabalho = sorted(df["WorkLifeBalance"].unique())
opcao_acoes = sorted(df["StockOptionLevel"].unique())
envolvimento_trabalho = sorted(df["JobInvolvement"].unique())

# colunas relacionadas a valores numéricos que terão a delimitação de valores mínimos e máximos nos sliders
colunas_slider = [
    "DistanceFromHome",
    "MonthlyIncome",
    "NumCompaniesWorked",
    "PercentSalaryHike",
    "TotalWorkingYears",
    "TrainingTimesLastYear",
    "YearsAtCompany",
    "YearsInCurrentRole",
    "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

# criando um dict comprehension para salvar o valor mínimo e máximo de cada coluna com valor numérico
colunas_slider_min_max = {
    coluna: {"min_value": df[coluna].min(), "max_value": df[coluna].max()}
    for coluna in colunas_slider
}

# colunas que tiveram m coeficiente sem tanta relevância para o resultado do modelo
colunas_ignoradas = (
    "Age",
    "DailyRate",
    "JobLevel",
    "HourlyRate",
    "MonthlyRate",
    "PerformanceRating",
)

# como o modelo vai ignorar as colunas_ignoradas, vamos passar um valor mediano como entrada
mediana_colunas_ignoradas = {
    coluna: df[coluna].median() for coluna in colunas_ignoradas
}

st.title("Prediction of employee friction")

st.markdown('''
🎯 Project Objective:

This application predicts the probability of employee attrition using a machine learning model trained on HR data, supporting data-driven retention decisions.
''')

# criando a divisão de containers na página, para separar as categorias de entradas de dados
with st.expander("**Personal information**", expanded=True):
    
    # criando colunas para separar os widgets
    coluna_esquerda, coluna_direita = st.columns(2)

    # widgets da coluna da esquerda
    with coluna_esquerda:
        widget_generos = st.radio(label="Gender", options=generos) # seleção de gêneros

    # widgets da coluna da direita
    with coluna_direita:
        widget_distancia_casa = st.slider(
            label="Distance from Home (in miles)", **colunas_slider_min_max["DistanceFromHome"]
        ) # slider com valores no intervalo de mínimo e máximo originais da variável


with st.expander("**Company routines**", expanded=True):

    # criando colunas para separar os widgets
    coluna_esquerda, coluna_direita = st.columns(2)

    # widgets da coluna da esquerda
    with coluna_esquerda:
        widget_departamento = st.selectbox("Department", departamentos)
        widget_viagem_negocios = st.selectbox("Business Travel", viagem_negocios)

    # widgets da coluna da direita
    with coluna_direita:
        widget_cargo = st.selectbox(
            "Job Role", 
            sorted(df[df["Department"] == widget_departamento]["JobRole"].unique())
        ) # procurando os cargos específicos para cada departamento
    
        widget_hora_extra = st.selectbox("Hora Extra", hora_extra)
    widget_renda_mensal = st.slider("Monthly Income ($)", **colunas_slider_min_max["MonthlyIncome"])

    
with st.expander("**Professional experience**", expanded=True):
    
    # criando colunas para separar os widgets
    coluna_esquerda, coluna_direita = st.columns(2)

    # widgets da coluna da esquerda
    with coluna_esquerda:
        widget_empresas_trabalhadas = st.slider("Number of Companies Worked", **colunas_slider_min_max["NumCompaniesWorked"])
        widget_anos_trabalhados = st.slider("Years in Current Position", **colunas_slider_min_max["TotalWorkingYears"])
        widget_anos_empresa = st.slider("Total Years Worked", **colunas_slider_min_max["YearsAtCompany"])

    # widgets da coluna da direita
    with coluna_direita:
        widget_anos_cargo_atual = st.slider("Years In Current Role", **colunas_slider_min_max["YearsInCurrentRole"])
        widget_anos_mesmo_gerente = st.slider("Years with the Current Manager", **colunas_slider_min_max["YearsWithCurrManager"])
        widget_anos_ultima_promocao = st.slider("Years Since Last Promotion", **colunas_slider_min_max["YearsSinceLastPromotion"])

        
with st.expander("**Incentives and metrics**", expanded=True):

    # criando colunas para separar os widgets
    coluna_esquerda, coluna_direita = st.columns(2)

    # widgets da coluna da esquerda
    with coluna_esquerda:
        widget_satisfacao_trabalho = st.selectbox(
            label="Job Satisfaction",
            options=satisfacao_trabalho,
            format_func=lambda numero: nivel_satisfacao_texto[numero] 
        )
        
        widget_satisfacao_colegas = st.selectbox(
            label="Satisfaction with Colleagues",
            options=satisfacao_colegas,
            format_func=lambda numero: nivel_satisfacao_texto[numero] 
        )

        widget_envolvimento_trabalho = st.selectbox(
            label="Work Involvement",
            options=envolvimento_trabalho,
            format_func=lambda numero: nivel_satisfacao_texto[numero] 
        )

        widget_aumento_salarial = st.slider(
            label="Salary Increase (%)", **colunas_slider_min_max["PercentSalaryHike"]
        )

    # widgets da coluna da direita
    with coluna_direita:
        widget_satisfacao_ambiente = st.selectbox(
            label="Satisfaction with the Work Environment",
            options=satisfacao_ambiente,
            format_func=lambda numero: nivel_satisfacao_texto[numero] 
        )

        widget_balanco_vida_trabalho = st.selectbox(
            label="Work-Life Balance",
            options=vida_trabalho,
            format_func=lambda numero: nivel_vida_trabalho_texto[numero] 
        )

        widget_opcao_acoes = st.radio(label="Stock Option", options=opcao_acoes, horizontal=True)

        widget_treinamentos_ultimo_ano = st.slider(
            label="Training in the Last Year", **colunas_slider_min_max["TrainingTimesLastYear"]
        )

# entradas do modelo
entrada_modelo = {
    "Age": mediana_colunas_ignoradas["Age"],
    "BusinessTravel": widget_viagem_negocios,
    "DailyRate": mediana_colunas_ignoradas["DailyRate"],
    "Department": widget_departamento,
    "DistanceFromHome": widget_distancia_casa,
    "Education": 5, # deixar salvo com o maior peso, que é o nível PhD
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": widget_satisfacao_ambiente,
    "Gender": widget_generos,
    "HourlyRate": mediana_colunas_ignoradas["HourlyRate"],
    "JobInvolvement": widget_envolvimento_trabalho,
    "JobLevel": mediana_colunas_ignoradas["JobLevel"],
    "JobRole": widget_cargo,
    "JobSatisfaction": widget_satisfacao_trabalho,
    "MaritalStatus": "Single", # deixar o maior peso em cima de Single
    "MonthlyIncome": widget_renda_mensal,
    "MonthlyRate": mediana_colunas_ignoradas["MonthlyRate"],
    "NumCompaniesWorked": widget_empresas_trabalhadas,
    "OverTime": widget_hora_extra,
    "PercentSalaryHike": widget_aumento_salarial,
    "PerformanceRating": mediana_colunas_ignoradas["PerformanceRating"],
    "RelationshipSatisfaction": widget_satisfacao_colegas,
    "StockOptionLevel": widget_opcao_acoes,
    "TotalWorkingYears": widget_anos_trabalhados,
    "TrainingTimesLastYear": widget_treinamentos_ultimo_ano,
    "WorkLifeBalance": widget_balanco_vida_trabalho,
    "YearsAtCompany": widget_anos_empresa,
    "YearsInCurrentRole": widget_anos_cargo_atual,
    "YearsSinceLastPromotion": widget_anos_ultima_promocao,
    "YearsWithCurrManager": widget_anos_mesmo_gerente,
}

# transformando as entradas do modelo em dataframe
df_entrada_modelo = pd.DataFrame([entrada_modelo])

# botão de previsão 
botao_previsao = st.button("Predict Friction")

# condição para ativar o botão
if botao_previsao:
    previsao = modelo.predict(df_entrada_modelo)[0]
    probabilidade_atrito = modelo.predict_proba(df_entrada_modelo)[0][1]

    # se classe 1, então a cor do texto será vermelho, se a classe não for 1a cor do texto será verde
    cor = ":red" if previsao == 1 else ":green" # os dois pontos (:) atribuem a cor ao texto

    # texto de probabilidade
    texto_probabilidade = (
        f"#### Probability of Attrition: {cor}[{probabilidade_atrito:.1%}]"
    )
    
    texto_atrito = (
        f"### Attrition: {cor}[{"Yes" if previsao == 1 else "No"}]"
    )

    st.markdown(texto_atrito)
    st.markdown(texto_probabilidade)
