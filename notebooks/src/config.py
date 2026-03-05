from pathlib import Path


PASTA_PROJETO = Path(__file__).resolve().parents[2]

PASTA_DADOS = PASTA_PROJETO / "dados"

# coloque abaixo o caminho para os arquivos de dados de seu projeto
DADOS_ORIGINAIS = PASTA_DADOS / "employee_attrition.csv"
DADOS_TRATADOS = PASTA_DADOS / "employee_attrition.parquet"

# coloque abaixo o caminho para os arquivos de modelos de seu projeto
PASTA_MODELOS = PASTA_PROJETO / "modelos"
MODELO_FINAL = PASTA_MODELOS / "logistic_regression_rus.joblib"

# coloque abaixo outros caminhos que você julgar necessário
PASTA_RELATORIOS = PASTA_PROJETO / "relatorios"
PASTA_IMAGENS = PASTA_RELATORIOS / "imagens"
IMAGEM_COEFICIENTES = PASTA_IMAGENS / "coeficientes.png"
IMAGEM_RESIDUOS = PASTA_IMAGENS / "residuos.png"
IMAGEM_RESIDUOS_ESTIMADOR =  PASTA_IMAGENS / "residuos_estimador.png"
IMAGEM_METRICAS_MODELOS = PASTA_IMAGENS / "comparar_metricas_modelos.png"
IMAGEM_FEATURE_IMPORTANCE = PASTA_IMAGENS / "features_importance.png"