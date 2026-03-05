import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from collections import Counter

from sklearn.model_selection import cross_validate, GridSearchCV

from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler

RANDOM_STATE = 42


def construir_pipeline_modelo_classificacao(classificador, preprocessor=None):
    '''Contruir pipeline do modelo.

        A contrução da pipeline espera uma condição para ser gerada, se o parâmetro preprocessor receber um valor diferente de None e receber um preprocessor criado, a pipeline criará a chave nomeada, receberá as colunas transformadas e um classificador. Caso o preprocessor permaneça com valor None, a pipeline será criada e receberá apenas o algoritmo do classificador, excluindo o pré-processamento. A pipeline após o pré-processamento passa por uma subamostragen via RandomUnderSampler, para reduzir a quantidades de registros da classe majoritária até o balanceamento com a classe minoritária, ou adoção de outros parâmetros de proporção das classes.
    
    Parâmetros
    --------------------------------------------
    classificador : sklearn.pipeline.Pipeline
        Pipeline.   
    preprocessor : ColumnsTransformer().
        Transformações de cada categoria ou tipo das features independentes. 

    
    Retornos
    --------------------------------------------
    sklearn.pipeline.Pipeline
        Será criado uma pipeline com as escalas das distribuições ajustadas.
    
    '''
    if preprocessor is not None:
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("sampler", RandomUnderSampler(sampling_strategy=0.35, random_state=RANDOM_STATE)),
                ("clf", classificador)
            ]
        )
    else:
        pipeline = Pipeline(
            [
                ("sampler", RandomUnderSampler(sampling_strategy=0.35, random_state=RANDOM_STATE)),
                ("clf", classificador)
            ]
        )

    model = pipeline

    return model


def treinar_e_validar_modelo_classificacao(
    X,
    y,
    cv,
    classificador,
    preprocessor=None,
):
    '''Treinar e validar o modelo.

    Recebe uma pipeline com as escalas das distribuições ajustada da função construir_pipeline_modelo_classificacao() e extrai os valores de algumas métricas do modelo.
    
    Parâmetros
    --------------------------------------------
    X : pd.DataFrame
        Dataframe com as variáveis independentes.
    y : pd.DataFrame
        Dataframe com a variável dependente.
    cv : function
        Recebe uma classe de validação cruzada externa, já que diferentes métodos podem ser utilizados em modelos de classificação, como por exemplo, se haverá extratificação ou não, tudo isso para o melhor treinamento do modelo.
    classificador : sklearn.pipeline.Pipeline
        Pipeline.
    preprocessor : ColumnsTransformer(). Por padrão é None.
        Transformações de cada categoria ou tipo das features independentes. 
    
    
    Retornos
    --------------------------------------------
    dict
        Valores das métricas a partir de uma validação cruzada.
    
    '''
    model = construir_pipeline_modelo_classificacao(
        classificador,
        preprocessor,
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=[
            "accuracy",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "average_precision",
        ],
    )

    return scores


def grid_search_cv_classificador(
    classificador,
    param_grid,
    cv,
    preprocessor=None,
    return_train_score=False,
    refit_metric="roc_auc",
):
    '''Pesquisa em grade para encontrar os melhores parâmetros de criação para um modelo de classificação.
    
    Parâmetros
    ---------------------------------------------------------
    classificador : sklearn."alguma tipo de modelo"."algum modelo de classificação"
        Usa o classificador do modelo.
    param_grid : dict
        Dicionário com os hiperparâmetros e seus valores de teste.
    cv : function
        Recebe uma classe de validação cruzada externa, já que diferentes métodos podem ser utilizados em modelos de classificação, como por exemplo, se haverá extratificação ou não, tudo isso para o melhor treinamento do modelo.
    preprocessor : default: None.
        Constrói a estrutura de uma pipeline de processamento.
    return_train_score : boo. Default: False
        Retorna a pontuação e treinamento. Default: False.
    refit_metric : str
        Métrica de desempate, passado pelo usuário, para encontrar a diferença no desempenho do modelo. Default: roc_auc.

        
    Retorno
    ---------------------------------------------------------
    Encontra os melhores parâmetros, segundo os pré-processamentos, transformações e classificadores passados, para que assim crie o melhor modelo.
    
    
    '''
    model = construir_pipeline_modelo_classificacao(classificador, preprocessor)

    grid_search = GridSearchCV(
        model,
        cv=cv,
        param_grid=param_grid,
        scoring=[
            "accuracy",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
            "roc_auc",
            "average_precision",
        ],
        refit=refit_metric,
        n_jobs=-1,
        return_train_score=return_train_score,
        verbose=1,
    )

    return grid_search


def grid_search_cv_results(grid_search):
    '''Retorna os valores das médias das métricas do modelo após a pesquisa de grade.

    Parâmetros
    __________________________________________________________________________
    grid_search: sklearn.model_selection._search.GridSearchCV
        Melhor estimador após realizar uma pesquisa de grade pelo GridSearchCV.


    Retorno
    __________________________________________________________________________
    pandas.core.series.Series
        Retorna do melhor estimador entre as possíveis combinações de parâmetros.

    
    '''
    cv_results = pd.DataFrame(grid_search.cv_results_)

    cv_results = cv_results[
        [
            "mean_test_accuracy",
            "mean_test_balanced_accuracy",
            "mean_test_f1",
            "mean_test_precision",
            "mean_test_recall",
            "mean_test_roc_auc",
            "mean_test_average_precision",
        ]
    ].iloc[grid_search.best_index_, :]

    return cv_results.T

    
def organiza_resultados(resultados):
    '''Organiza os resultados das métricas do modelo e transforma em um dataframe.

    Alguns passos são realizados para chegar no dataframe ideal para trabalho. Primeiro foi criado uma coluna chamada time_seconds que recebe a soma de fit_time e score_time. O dataframe precisa passar por uma transposição, para inverter a posição das colunas com os índices, ter seus índices resetados, para que os índices virem uma coluna e essa coluna seja renomeada como "model", para pegar o nome do modelo que as métricas correspondem. 
    
    Será realizada uma explosão com os valores do dataframe, que atualmente teriam o nome do modelo e os valores das métricas agrupados em um np.array ocupando apenas uma célula e não cada um valor em uma linha. O método pd.explode recebe algo que se parece com uma lista para uma coluna, enquanto replica os valores do índice. O fatiamente ([1:]) será incluído para selecionar apenas os valor da segunda coluna em diante, já que o nome do modelo não consta como array e sim string, depois precisa transformar essas colunas passadas em uma lista. Como o fatiamento pegou apenas da segunda coluna em diante ([1:]), o nome da primeira coluna será replicado de acordo com os arrays das células que teve cada um de seus valores transformados em linhas. Novamente os índices foram resetados para corrigir um problema causado pela explosão, que é replicar o índice também, por exemplo, [0, 0, 0, 0, 1, 1, 1, 1] e deveria ser [0, 1, 2, 3, 4, 5, 6, 7].
    
    Um problema a ser corrigido é o tipo das features, que a partir da inclusão dos valores em um array, todas viraram do tipo 'object', já que o pandas não reconheceu tais valores como numéricos. Será usado um try (tentar/forçar) para transformar as colunas que possam ser numéricas em tipo numérica, e o except ValueError será usado para ignorar o erro, que vai acontecer em valores de texto como na coluna model, e continuar tentando transformar a próxima coluna em tipo numérico.
    
    
    Parâmetros
    --------------------------------------------
    resultados : dict
        Dicionário contendo as chaves e valores referentes às métricas do modelo ou dos modelos.
    
    Retornos
    --------------------------------------------
    pd.DataFrame
        Dataframe contendo os valores das métricas de cada modelo.
    
    '''
    for chave, valor in resultados.items():
        resultados[chave]["time_seconds"] = (
            resultados[chave]["fit_time"] + resultados[chave]["score_time"]
        )

    df_resultados = (
        pd.DataFrame(resultados).T.reset_index().rename(columns={"index": "model"})
    )

    df_resultados_expandido = df_resultados.explode(
        df_resultados.columns[1:].to_list()
    ).reset_index(drop=True)

    try:
        df_resultados_expandido = df_resultados_expandido.apply(pd.to_numeric)
    except ValueError:
        pass

    return df_resultados_expandido

def plot_qtd_apos_sampler(grid_search, X, y, colunas_numericas):
    '''Exibir a quantidade de dados de cada classe antes e depois da Subamostragem.

    Parâmetros
    --------------------------------------------------------
    X: pandas.core.frame.DataFrame
        A varável contendo o X do dataframe.
    y: numpy.ndarray
        A varável contendo o y do dataframe.
    colunas_numericas: str
        Colunas numéricas do dataframe para plotar o gráfico de dispersão.
    
    '''
    X_res, y_res = grid_search.best_estimator_["sampler"].fit_resample(X, y)

    fig, axs = plt.subplots(1, 2, figsize=(10, 6), tight_layout=True, sharey=True)

    display(pd.DataFrame({
        "antes": Counter(y),
        "depois": Counter(y_res)
    }).T.astype(int))
    
    sns.scatterplot(x=X[colunas_numericas[0]], y=X[colunas_numericas[1]], hue=y, ax=axs[0], alpha=0.7)
    
    sns.scatterplot(x=X_res[colunas_numericas[0]], y=X_res[colunas_numericas[1]], hue=y_res, ax=axs[1], alpha=0.7)
    axs[0].set_title("Antes da Subamostragem")
    axs[1].set_title("Depois da Subamostragem")

    plt.show()