# Previsão de Atrito de Funcionários com Modelo de Machine Learning

---
## 🧠 Descrição do Projeto

Este projeto tem como objetivo desenvolver um modelo de Machine Learning supervisionado para estimar a probabilidade de desligamento de funcionários (Attrition), a partir de características demográficas, profissionais e comportamentais registradas em um conjunto de dados de recursos humanos.

Além da previsão do desligamento, o projeto investiga as características associadas a esse comportamento, permitindo identificar padrões e relações relevantes nos dados. Essa análise amplia a capacidade interpretativa do modelo e contribui para uma compreensão mais aprofundada do fenômeno de saída de funcionários sob uma perspectiva analítica.

---
## 🔍 Principais insights da análise

- Fatores relacionados à satisfação no trabalho, viagens a negócio, salário, horas extras e tempo de empresa apresentaram maior associação com o atrito, indicando pontos críticos para retenção.
- Funcionários com menor tempo de vínculo demonstraram maior probabilidade de desligamento, especialmente nos períodos iniciais.
- Características ligadas à estabilidade e engajamento também influenciam a permanência, não apenas variáveis diretamente associadas ao desligamento.

## 📈 Importância das Variáveis

Como o modelo foi construído utilizando **Regressão Logística**, a interpretação da influência das variáveis foi realizada por meio do **Odds Ratio (e^β)**.

Essa métrica indica quanto as **chances de um funcionário deixar a empresa mudam** quando há variação em cada variável explicativa.

- **Odds Ratio > 1** → aumenta as chances de atrito  
- **Odds Ratio < 1** → reduz as chances de atrito  

O gráfico abaixo apresenta as variáveis mais influentes no modelo, interpretadas em termos de odds ratio.

![importance_features.png](relatorios/imagens/importance_features.png)

---
### ⚠️ Desafios do problema

- O atrito apresenta forte desbalanceamento entre as classes, cenário comum em ambientes corporativos com baixa rotatividade, exigindo estratégias específicas durante a modelagem.

---
## 🧩 Principais resultados
O estudo foi dividido em três partes principais, cada uma com seu próprio caderno na pasta `notebooks`:

1. **Análise exploratória e pré-processamento nos dados:** Limpeza, tratamento e exploração dos dados para compreender o perfil dos funcionários, analisar distribuições, relações com o target, correlações e otimização do uso de memória. [Caderno 1](notebooks/01_jb_eda.ipynb)

2. **Comparação de modelos:** Teste e avaliação de diferentes algoritmos com tratamento de desbalanceamento, utilizando métricas como Recall, Precision e Average Precision. Inclui análise de importância das variáveis e matriz de confusão. [Caderno 2](notebooks/02_jb_modelos.ipynb).

3. **Modelagem com subamostragem:** Aplicação de Random Undersampling na pipeline, análise das probabilidades de atrito, salvamento do modelo final e elaboração de um plano de ação orientado por dados. [Caderno 3](notebooks/03_jb_modelos_rus.ipynb).

Além de identificar fatores associados ao desligamento, o projeto também busca compreender os elementos relacionados à permanência dos funcionários na organização.
O desempenho do modelo final foi avaliado utilizando a Área Sob a Curva Precisão-Recall (AUPRC), métrica adequada para problemas com classes desbalanceadas, pois considera simultaneamente precisão e recall, oferecendo uma avaliação mais realista do desempenho do modelo. Abaixo, uma comparação das métricas do modelo:

![comparar_metricas_modelos.png](relatorios/imagens/comparar_metricas_modelos.png)

---
## 🔬 Demonstração: Aplicativo Streamlit
O modelo treinado foi exportado e integrado a um aplicativo web desenvolvido em **Streamlit**, com o objetivo de apoiar decisões de retenção de funcionários baseadas em dados.

![streamlit_part1.png](relatorios/imagens/streamlit_parte1.png)

![streamlit_part2.png](relatorios/imagens/streamlit_parte2.png)

O modelo final está disponível para interação por meio do aplicativo Streamlit, no qual os usuários podem:
- Inserir dados de entrada;
- Visualizar predições do modelo;
- Apoiar decisões estratégicas de retenção.

[![streamlit app](https://img.shields.io/badge/-Streamlit%20app-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://previsaoatritofuncionarios.streamlit.app)

---
## 📊 Conclusão

O modelo apresentou desempenho consistente na identificação de funcionários com maior risco de desligamento em um cenário realista de dados desbalanceados. Os resultados demonstram o potencial do uso de Machine Learning como ferramenta de apoio à gestão de pessoas, permitindo direcionar ações preventivas de retenção com base em evidências analíticas.

A matriz de confusão abaixo ilustra o comportamento do modelo final na classificação dos funcionários quanto ao risco de atrito:

![matriz_confusao.png](relatorios/imagens/matriz_confusao.png)

Esses resultados fundamentam o plano de ação proposto, focado em satisfação, carga de trabalho e engajamento.

---
### 🎯 Plano de Ação

1. **Reduzir Horas Extras**
    - Identificar por que elas acontecem.
    - Identificar necessidade de pessoal, processos ou tecnologia.
    - Implementar ajustes para diminuir a necessidade de horas extras.
2. **Rever Viagens a Negócios**
    - Avaliar se é possível reduzir viagens, especialmente na área de vendas.
    - Substituir por reuniões virtuais quando possível.
    - Reorganizar rotas e responsabilidades.
3. **Revisar Salários**
    - Comparar salários por setor e nível com o mercado
    - Ajustar cargos defasados.
    - Melhorar políticas de promoção e progressão salarial.
4. **Melhorar Clima e Liderança**
    - Fortalecer programas de reconhecimento.
    - Treinar líderes para melhorar o relacionamento com suas equipes.
    - Realizar ações de acompanhamento do clima organizacional.
5. **Monitorar Resultados**
    - Acompanhar horas extras, viagens e turnover regularmente.
    - Revisar o plano conforme os resultados aparecem.

---
## 📂 Estrutura do Projeto

```
├── dados/                            <- Conjunto de dados (.parquet, .zip)


├── modelos/                          <- Modelos treinados e serializados
├── notebooks/
│   ├── 01_jb_eda.ipynb               <- Análise exploratória dos dados
│   ├── 02_jb_modelos.ipynb           <- Modelos e métricas
│   ├── 03_jb_modelos_rus.ipynb       <- Modelos com subamostragem
│   └── src/                          <- Código-fonte modularizado
│       ├── __init__.py
│       ├── auxiliares.py
│       ├── config.py
│       ├── graficos.py
│       ├── models.py
│       └── models_rus.py
├── referencias/                      <- Dicionário de dados e documentação
├── relatorios/                       <- Imagens e relatórios gerados
├── home.py                           <- Aplicativo Web Streamlit
├── LICENSE
├── requirements.txt                  <- Requisitos de ambiente Conda
├── README.md
```

---
## 🧰 Tecnologias Utilizadas
```
- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- LightGBM
- XGBoost
- Imbalanced-learn
- Jupyter Notebook
- Joblib
- Streamlit
```

Todas as dependências necessárias para executar o projeto estão listadas no arquivo `requirements.txt`.

---
## ⚙️ Configuração do Ambiente

1. Faça o clone do repositório:
    ```bash
    git clone git@github.com:jaackbarbosa/previsao_atrito_funcionarios.git
    ```

2. Crie um ambiente conda:
    ```bash
    conda create -n atrito_funcionarios python=3.12
    ```
    
3. Ative o ambiente:
    ```bash
    conda activate atrito_funcionarios
    ```
    
4. Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```

> Todas as dependências estão listadas no arquivo `requirements.txt`, utilizado para garantir compatibilidade com o deploy do aplicativo no Streamlit.
---
## 📜Licença

Este projeto está licenciado sob a [MIT License](LICENSE).

---
## 👤 Autor

**Desenvolvido por:** Jackson da Silva Barbosa  
🔗 [LinkedIn](https://www.linkedin.com/in/jaacksilva/)  
💻 [GitHub](https://github.com/jaackbarbosa)  
