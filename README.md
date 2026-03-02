# ML Paradigms in Practice — Supervisionado, Não Supervisionado e Reforço com Dashboards Interativos

Este repositório apresenta **três aplicações práticas do dia a dia** que caracterizam os principais paradigmas de Machine Learning:

1. **Aprendizagem Supervisionada** — previsão/classificação com rótulos
2. **Aprendizagem Não Supervisionada** — descoberta de padrões/segmentação sem rótulos
3. **Aprendizagem por Reforço** — tomada de decisão sequencial por maximização de recompensa

Para cada aplicação, o projeto utiliza **datasets reais**, implementa **métricas relevantes** e disponibiliza um **dashboard interativo** para exploração dos resultados.

---

## Objetivos do projeto

- Propor 3 aplicações práticas (uma por paradigma)
- Selecionar algoritmos adequados ao contexto
- Implementar pipeline em Python com:
  - preparação de dados
  - treino/avaliação
  - métricas
- Construir um **dashboard interativo** para cada aplicação
- Facilitar a apresentação/explicação dos blocos de código, dataset e interpretação dos resultados

---

## Organização do repositório

```text
app/
  app_streamlit.py          # dashboard interativo (UI)
src/
  ml_core.py                # regras de negócio, treino, métricas, utilidades
notebooks/
  trabalho_ciencia_dados.ipynb   # desenvolvimento/explicações e experimentos
data/                        # (não versionado) datasets locais
docs/
  screenshots/               # prints do dashboard para o GitHub
requirements.txt
README.md
.gitignore