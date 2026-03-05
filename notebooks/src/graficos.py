import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.ticker import EngFormatter

from .models import RANDOM_STATE
from .config import (
    IMAGEM_COEFICIENTES,
    IMAGEM_RESIDUOS,
    IMAGEM_RESIDUOS_ESTIMADOR,
    IMAGEM_METRICAS_MODELOS,
    IMAGEM_FEATURE_IMPORTANCE
)

PALETTE = "coolwarm"
SCATTER_ALPHA = 0.2

sns.set_theme(palette="bright")


def plot_coeficientes(df_coefs, tituto="Coeficientes", salvar_imagem=False):
    '''Criando um gráfico de barras horizontais ilustrando os coeficientes angulares positivos, neutros e negativos.
    
    Parâmetros
    --------------------------------
    df_coeficietes : pd.DataFrame
        Recebe um DataFrame de coeficientes ordenados.
    titulo : str
        inclui um título

    Retorno
    --------------------------------
    plt.show
        gráfico de barras verticais com uma linha cruzando x=0 (vertical) e removendo a legenda.
    
    '''
    fig, ax = plt.subplots(figsize=(10, 10), tight_layout=True)
    
    df_coefs.plot.barh(ax=ax)
    plt.title(tituto)
    plt.axvline(x=0, color=".5")
    plt.xlabel("Coeficientes")
    plt.gca().get_legend().remove()

    if salvar_imagem:
        return plt.savefig(IMAGEM_COEFICIENTES, bbox_inches="tight")

    plt.show()


def plot_residuos(y_true, y_pred, salvar_imagem=False):
    '''Criação de gráficos para analisar diferença entre resíduos.

    Parâmetros
    ----------------------------------------
    y_true : np.array ou pd.Series
        Variável com os valores verdadeiros/reais/observados.
    y_pred : np.array ou pd.Series
        Variável com os valores previstos.

    Retorno
    ---------------------------------------
    plt.show
        Retorna três gráficos para as seguintes análises:
            Histograma - assimetria ( +/-) ou simetria dos resíduos.
            Dispersão - desenha os resíduos, ou seja, a diferença entre os valores observados e previstos (eixo y) versus os valores previstos (eixo x).
            Dispersão - desenha os valores observados (eixo y) versus os valores previstos (eixo x).
    '''

    residuos = y_true - y_pred

    fig, axs = plt.subplots(1, 3, figsize=(12, 6))

    sns.histplot(residuos, kde=True, ax=axs[0])

    error_display_01 = PredictionErrorDisplay.from_predictions(
        y_true=y_true, y_pred=y_pred, kind="residual_vs_predicted", ax=axs[1]
    )

    error_display_02 = PredictionErrorDisplay.from_predictions(
        y_true=y_true, y_pred=y_pred, kind="actual_vs_predicted", ax=axs[2]
    )

    plt.tight_layout()

    if salvar_imagem:
        return plt.savefig(IMAGEM_RESIDUOS, bbox_inches="tight")

    plt.show()


def plot_residuos_estimador(estimator, X, y, eng_formatter=False, fracao_amostra=0.25, salvar_imagem=False):
    '''Criação de gráficos para analisar diferença entre resíduos.

    Parâmetros
    ----------------------------------------
    estimator : 
    X :
    y : np.array ou pd.Series
        
    eng_formatter : 
    fracao_amostra : 

    Retorno
    ---------------------------------------
    plt.show
        Retorna três gráficos para as seguintes análises:
            Histograma - assimetria ( +/-) ou simetria dos resíduos.
            Dispersão - desenha os resíduos, ou seja, a diferença entre os valores observados e previstos (eixo y) versus os valores previstos (eixo x).
            Dispersão - desenha os valores observados (eixo y) versus os valores previstos (eixo x).
    '''

    fig, axs = plt.subplots(1, 3, figsize=(12, 6))

    error_display_01 = PredictionErrorDisplay.from_estimator(
        estimator,
        X,
        y,
        kind="residual_vs_predicted",
        ax=axs[1],
        random_state=RANDOM_STATE,
        scatter_kwargs={"alpha": SCATTER_ALPHA},
        subsample=fracao_amostra,
    )

    error_display_02 = PredictionErrorDisplay.from_estimator(
        estimator,
        X,
        y,
        kind="actual_vs_predicted",
        ax=axs[2],
        random_state=RANDOM_STATE,
        scatter_kwargs={"alpha": SCATTER_ALPHA},
        subsample=fracao_amostra,
    )

    residuos = error_display_01.y_true - error_display_01.y_pred

    sns.histplot(residuos, kde=True, ax=axs[0])

    if eng_formatter:
        for ax in axs:
            ax.yaxis.set_major_formatter(EngFormatter())
            ax.xaxis.set_major_formatter(EngFormatter())

    plt.tight_layout()

    if salvar_imagem:
        return plt.savefig(IMAGEM_RESIDUOS_ESTIMADOR, bbox_inches="tight")

    plt.show()


def plot_comparar_metricas_modelos(df_resultados, salvar_imagem=False):
    '''Compara as métricas dos modelos de classificação.
    
    Parâmetro:
    --------------------------------------------------------
    df_resultados: pandas.core.frame.DataFrame
        Usa um DataFrame com as métricas dos modelos.
    salvar_imagem : boo. Default=False
        Salva a imagem gerada para uso externo.
    
    retorno
    --------------------------------------------------------
    Boxplots com a comparação do desempenho dos modelos em cada métrica.
    
    '''
    fig, axs = plt.subplots(4, 2, figsize=(9, 9), sharex=True)

    comparar_metricas = [
        "time_seconds",
        "test_accuracy",
        "test_balanced_accuracy",
        "test_f1",
        "test_precision",
        "test_recall",
        "test_roc_auc",
        "test_average_precision",
    ]

    nomes_metricas = [
        "Tempo (s)",
        "Acurácia",
        "Acurácia balanceada",
        "F1",
        "Precisão",
        "Recall",
        "AUROC",
        "AUPRC",
    ]

    for ax, metrica, nome in zip(axs.flatten(), comparar_metricas, nomes_metricas):
        sns.boxplot(
            x="model",
            y=metrica,
            data=df_resultados,
            ax=ax,
            showmeans=True,
        )
        ax.set_title(nome)
        ax.set_ylabel(nome)
        ax.tick_params(axis="x", rotation=90)

    plt.tight_layout()

    if salvar_imagem:
        return plt.savefig("../relatorios/imagens/comparar_metricas_modelos.png", bbox_inches="tight")

    plt.show()