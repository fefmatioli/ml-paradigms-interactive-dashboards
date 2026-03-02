import streamlit as st
import pandas as pd
import plotly.express as px

from ml_core import (
    load_telco_churn, train_churn,
    load_olist_joined, rfm_table, fit_kmeans, market_basket,
    load_daily_demand, InventoryEnv, q_learn, load_olist_joined_synthetic
)

from sklearn.metrics import confusion_matrix

st.set_page_config(page_title="Dashboard — Três Aplicações de ML", layout="wide")
st.title("Dashboard — Três Aplicações de ML")

# ---------- helpers ----------
def df_head(df: pd.DataFrame, n: int = 10):
    st.dataframe(df.head(n), use_container_width=True)

def metric_line(k: str, v):
    st.markdown(f"**{k}:** {v}")

# ---------- TABS ----------
tab1, tab2, tab3 = st.tabs([
    "Churn (Supervisionado)",
    "Segmentação (Não Supervisionado)",
    "Reposição (Reforço)"
])

# =========================
# TAB 1 — CHURN
# =========================
with tab1:
    st.subheader("Churn (Supervisionado)")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        fonte = st.radio(
            "Fonte de dados",
            ["Local (data/churn)", "Exemplo por URL", "CSV enviado"],
            index=0,
            horizontal=True
        )

        target = st.text_input("Coluna alvo binária", value="Churn")

        csv = None
        if fonte == "CSV enviado":
            csv = st.file_uploader("Envie seu CSV de churn", type=["csv"])

        btn = st.button("Rodar churn")

        if btn:
            try:
                if fonte == "Local (data/churn)":
                    df = load_telco_churn()
                elif fonte == "Exemplo por URL":
                    df = load_telco_churn(force_url=True)
                else:
                    if csv is None:
                        st.warning("Envie um CSV para continuar.")
                        st.stop()
                    df = pd.read_csv(csv)

                model, proba, y_test, metrics, roc_fig, pr_fig, dist_fig = train_churn(df, target=target)

                st.markdown("### Métricas principais")
                mcol = st.columns(4)
                mcol[0].metric("ROC AUC", f"{metrics['roc_auc']:.3f}")
                mcol[1].metric("PR AUC", f"{metrics['pr_auc']:.3f}")
                mcol[2].metric("F1 ótimo", f"{metrics['f1_opt']:.3f}")
                mcol[3].metric("Limiar ótimo", f"{metrics['thr_opt']:.2f}")

                st.markdown("### Curvas")
                g1, g2, g3 = st.columns(3)
                g1.plotly_chart(roc_fig, use_container_width=True)
                g2.plotly_chart(pr_fig, use_container_width=True)
                g3.plotly_chart(dist_fig, use_container_width=True)

                from sklearn.metrics import confusion_matrix
                import plotly.express as px
                y_pred = (proba >= metrics["thr_opt"]).astype(int)
                cm = confusion_matrix(y_test, y_pred)
                cm_fig = px.imshow(
                    cm, text_auto=True,
                    labels=dict(x="Predito", y="Verdadeiro"),
                    title=f"Matriz de Confusão — limiar {metrics['thr_opt']:.2f}"
                )
                st.markdown("### Matriz de confusão (com limiar ótimo)")
                st.plotly_chart(cm_fig, use_container_width=True)

                with st.expander("Como interpretar estes resultados"):
                    st.markdown(
                        "- **ROC AUC** mede separabilidade geral; **PR AUC** é preferível com classe rara.\n"
                        "- O **limiar ótimo (F1)** equilibra precisão e revocação; ajuste conforme custo de FP vs FN.\n"
                        "- A **matriz de confusão** atesta o trade-off sob o limiar escolhido e orienta o plano de ação."
                    )

            except Exception as e:
                st.error(f"Erro ao rodar churn: {e}")

    with col_right:
        st.markdown("### Sobre esta aba")
        st.markdown(
            "Pipeline: One-Hot para categóricas, padronização de numéricas e Regressão Logística. "
            "Os gráficos exibem ROC, Precision-Recall e distribuição de probabilidades."
        )

# =========================
# TAB 2 — SEGMENTAÇÃO
# =========================
with tab2:
    st.subheader("Segmentação (Não Supervisionado)")

    fonte = st.radio(
        "Fonte de dados",
        ["Exemplo sintético", "Olist local (pasta data/olist)", "CSV único enviado"],
        index=0,
        horizontal=True
    )

    id_col = st.text_input("Coluna de cliente", value="customer_id")
    date_col = st.text_input("Coluna de data", value="order_purchase_timestamp")
    value_col = st.text_input("Coluna de valor total do pedido", value="order_value")
    k = st.slider("Número de clusters (K)", 2, 10, 4)
    do_rules = st.checkbox("Gerar regras de associação (requer order_id e product_id)", value=False)

    csv = None
    if fonte == "CSV único enviado":
        csv = st.file_uploader("Envie um CSV com colunas mínimas (id, data, valor)", type=["csv"], key="seg_csv")

    if st.button("Rodar segmentação"):
        try:
            if fonte == "Exemplo sintético":
                orders = load_olist_joined_synthetic()
            elif fonte == "Olist local (pasta data/olist)":
                orders = load_olist_joined()
            else:
                if csv is None:
                    st.warning("Envie um CSV para continuar.")
                    st.stop()
                orders = pd.read_csv(csv, parse_dates=[date_col])

            if value_col not in orders.columns:
                st.error(f"Coluna '{value_col}' não encontrada no dataframe.")
                st.stop()

            rfm = rfm_table(orders, id_col=id_col, date_col=date_col, value_col=value_col)
            km, m, scatter, labels = fit_kmeans(rfm, int(k))

            st.markdown("### Métricas de clusterização")
            mcol = st.columns(3)
            mcol[0].metric("Silhouette (↑)", f"{m['silhouette']:.3f}" if pd.notna(m["silhouette"]) else "n/a")
            mcol[1].metric("Davies-Bouldin (↓)", f"{m['davies_bouldin']:.3f}" if pd.notna(m["davies_bouldin"]) else "n/a")
            mcol[2].metric("Calinski-Harabasz (↑)", f"{m['calinski_harabasz']:.1f}" if pd.notna(m["calinski_harabasz"]) else "n/a")

            rfm_out = rfm.copy(); rfm_out["cluster"] = labels
            st.markdown("### Amostra RFM com cluster")
            st.dataframe(rfm_out.head(10), use_container_width=True)

            st.markdown("### Estatísticas por cluster (médias R, F, M)")
            desc = rfm_out.groupby("cluster")[["recency","frequency","monetary"]].mean().round(1)
            st.dataframe(desc, use_container_width=True)

            st.markdown("### Visualização (PCA 2D)")
            st.plotly_chart(scatter, use_container_width=True)

            if do_rules and {"order_id","product_id"}.issubset(orders.columns):
                try:
                    st.markdown("### Regras de associação (top 20)")
                    rules_df = market_basket(orders[["order_id","product_id"]].dropna())
                    if not rules_df.empty:
                        st.dataframe(rules_df.head(20), use_container_width=True)
                    else:
                        st.info("Sem regras com suporte/confiança mínimos.")
                except Exception as ex:
                    st.warning(f"Regras não geradas: {ex}")

            with st.expander("Como interpretar estes resultados"):
                st.markdown(
                    "- Com Olist real, **order_value** vem da soma dos pagamentos por pedido, que representa receita de pedido e define o 'M' do RFM.\n"
                    "- Avalie **K** comparando Silhouette, Davies-Bouldin e Calinski-Harabasz, e valide a coerência de negócio olhando as médias por cluster.\n"
                    "- Nomeie clusters por perfil de RFM e proponha ações, como reativação para alta recência e baixo monetário, e fidelização para alta frequência."
                )
        except Exception as e:
            st.error(f"Erro na segmentação: {e}")

# =========================
# TAB 3 — REFORÇO
# =========================
with tab3:
    st.subheader("Reposição (Reforço)")

    fonte_rl = st.radio(
        "Fonte de dados da demanda",
        ["Bike Sharing UCI (recomendado)", "Automático (URL com fallback)", "Real por URL", "CSV local", "Sintético"],
        index=0,
        horizontal=True
    ) #alterado

    local_csv = None
    if fonte_rl == "CSV local":
        local_csv = st.file_uploader("Envie CSV com uma coluna 'demand' (ou 1ª coluna será usada)", type=["csv"], key="rl_csv")

    episodes = st.slider("Episódios de treinamento", 10, 300, 100, 10)
    max_inv = st.slider("Estoque máximo", 20, 300, 100, 10)
    lead = st.slider("Lead-time (dias)", 0, 5, 1, 1)
    h = st.number_input("Custo de estocagem por unidade", value=0.1)
    p = st.number_input("Preço de venda por unidade", value=1.0)
    b = st.number_input("Penalidade por ruptura", value=3.0)

    if st.button("Treinar política"):
        try:
            if fonte_rl == "Automático (URL com fallback)":
                demand, origem = load_daily_demand(source="")
            elif fonte_rl == "Bike Sharing UCI (recomendado)":
                demand, origem = load_daily_demand(source="bike")
            elif fonte_rl == "Real por URL":
                demand, origem = load_daily_demand(source="url")
            elif fonte_rl == "CSV local":
                if local_csv is None:
                    st.warning("Envie um CSV local para continuar.")
                    st.stop()
                demand, origem = load_daily_demand(source="local", local_path=local_csv)
            else:
                demand, origem = load_daily_demand(source="synthetic")

            st.caption(f"Fonte utilizada: **{origem}**")

            env = InventoryEnv(demand["demand"], max_inv=int(max_inv), lead=int(lead), h=float(h), p=float(p), b=float(b))
            Q, rewards = q_learn(env, episodes=int(episodes))

            st.markdown("### Recompensas por episódio (política aprendida)")
            st.plotly_chart(
                px.line(rewards, title="Aprendizado: Recompensa por Episódio",
                        labels={"value": "Recompensa", "index": "Episódio"}),
                use_container_width=True
            )

            # Avaliação padronizada
            from ml_core import evaluate_policy, newsvendor_quantile, InventoryEnv
            q_star = newsvendor_quantile(h=float(h), b=float(b))

            eval_learned = evaluate_policy(InventoryEnv, demand["demand"], episodes=int(episodes),
                                           max_inv=int(max_inv), lead=int(lead), h=float(h), p=float(p), b=float(b),
                                           policy="learned", Q=Q)

            eval_fixed  = evaluate_policy(InventoryEnv, demand["demand"], episodes=int(episodes),
                                           max_inv=int(max_inv), lead=int(lead), h=float(h), p=float(p), b=float(b),
                                           policy="fixed", action_fixed=1)

            eval_news   = evaluate_policy(InventoryEnv, demand["demand"], episodes=int(episodes),
                                           max_inv=int(max_inv), lead=int(lead), h=float(h), p=float(p), b=float(b),
                                           policy="newsvendor", quantile=q_star)

            st.markdown("### Comparativo de políticas")
            comp_df = pd.DataFrame({
                "política": ["aprendida", "fixed", "newsvendor"],
                "recompensa_média": [eval_learned["avg_reward"], eval_fixed["avg_reward"], eval_news["avg_reward"]],
                "nível_serviço": [eval_learned["service_level"], eval_fixed["service_level"], eval_news["service_level"]],
                "taxa_ruptura": [eval_learned["stockout_rate"], eval_fixed["stockout_rate"], eval_news["stockout_rate"]],
                "estoque_médio_final": [eval_learned["avg_end_inventory"], eval_fixed["avg_end_inventory"], eval_news["avg_end_inventory"]],
                "ação_média": [eval_learned["avg_action_qty"], eval_fixed["avg_action_qty"], eval_news["avg_action_qty"]],
            })
            st.dataframe(comp_df.round(3), use_container_width=True)

            r_df = pd.DataFrame({
                "aprendida": eval_learned["rewards"],
                "fixed": eval_fixed["rewards"],
                "newsvendor": eval_news["rewards"]
            })
            r_long = r_df.melt(var_name="política", value_name="recompensa")
            st.plotly_chart(px.box(r_long, x="política", y="recompensa", title="Distribuição de recompensas por política"),
                            use_container_width=True)

            st.json({
                "quantil_newsvendor": round(q_star, 3),
                "observação": "quantil ótimo depende da relação entre custo de falta (b) e custo de excesso (h); quanto maior b, mais conservadora a política."
            })

            with st.expander("Como interpretar estes resultados"):
                st.markdown(
                    "- **Nível de serviço** mede a fração atendida da demanda; **taxa de ruptura** mede a fração perdida. "
                    "A política aprendida deve superar a baseline trivial e competir com a política de quantil em cenários estáveis.  \n"
                    "- Quando **b ≫ h**, o quantil ótimo se aproxima de 1 e a política tende a estocar mais, elevando serviço e custos; "
                    "quando **h ≫ b**, o sistema aceita mais rupturas para reduzir excesso.  \n"
                    "- Use os gráficos de distribuição de recompensas para reportar **robustez** e **variabilidade** entre episódios, "
                    "o que é essencial em decisões operacionais repetidas."
                )
        except Exception as e:
            st.error(f"Erro no reforço: {e}")