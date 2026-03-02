# ml_core.py
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, Dict, Any

# ======== SUPERVISIONADO (CHURN) ========

def load_telco_churn(
    data_dir: str = r"C:\Users\Fernanda\Desktop\CD\data\chrun",
    force_url: bool = False
) -> pd.DataFrame:
    from pathlib import Path

    def _clean(df: pd.DataFrame) -> pd.DataFrame:
        if "TotalCharges" in df.columns:
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        if "Churn" not in df.columns:
            if "churn" in df.columns:
                df = df.rename(columns={"churn": "Churn"})
            elif "Exited" in df.columns:
                df = df.rename(columns={"Exited": "Churn"})
        return df

    # 1) tenta local
    if not force_url and data_dir:
        p = Path(data_dir)
        if p.exists():
            for csv in sorted(p.glob("*.csv")):
                try:
                    tmp = pd.read_csv(csv)
                    cols = set(c.lower() for c in tmp.columns)
                    if {"churn", "exited"} & cols:
                        return _clean(tmp)
                    if "customerid" in cols or "totalcharges" in cols:
                        return _clean(tmp)
                except Exception:
                    pass  
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    return _clean(df)

def _prep_xy(df: pd.DataFrame, target: str):
    y = df[target].copy()
    if y.dtype == object:
        mapping = {"Yes": 1, "No": 0, "Sim": 1, "Não": 0, "Nao": 0}
        y = y.map(lambda v: mapping.get(str(v), v))
    y = pd.to_numeric(y, errors="coerce").astype("Int64")
    X = df.drop(columns=[target], errors="ignore")
    # drop de ids óbvios
    for col in ["customerID", "CustomerID", "id"]:
        if col in X.columns:
            X = X.drop(columns=[col])
    return X, y

def train_churn(df: pd.DataFrame, target: str = "Churn"):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve, f1_score
    import plotly.express as px
    import plotly.graph_objects as go

    assert target in df.columns, f"Coluna alvo '{target}' não encontrada no dataframe."
    df = df.dropna(subset=[target]).copy()  # alvo não pode ser NaN

    X, y = _prep_xy(df, target)
    mask = y.notna()
    X, y = X.loc[mask].copy(), y.loc[mask].astype(int)

    # separa colunas
    cat_cols = [c for c in X.columns if X[c].dtype == "object" or X[c].dtype.name == "category" or X[c].dtype == "bool"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # pipelines de transformação com imputação
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, cat_cols),
            ("num", num_pipe, num_cols),
        ],
        remainder="drop"
    )

    model = Pipeline(steps=[
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)

    # probabilidades positivas
    proba = model.predict_proba(X_test)[:, 1]

    # métricas
    roc_auc = roc_auc_score(y_test, proba)
    pr_auc = average_precision_score(y_test, proba)

    # limiar ótimo por F1
    ps, rs, ths = precision_recall_curve(y_test, proba)
    f1s = 2 * ps * rs / (ps + rs + 1e-12)
    thr_opt = float(ths[np.nanargmax(f1s[:-1])]) if len(ths) > 0 else 0.5
    f1_opt = float(np.nanmax(f1s))

    # figuras
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    roc_fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
    roc_fig.update_layout(title=f"ROC — AUC={roc_auc:.3f}", xaxis_title="FPR", yaxis_title="TPR")

    pr_fig = go.Figure(go.Scatter(x=rs, y=ps, mode="lines", name="PR"))
    pr_fig.update_layout(title=f"Precision-Recall — AP={pr_auc:.3f}", xaxis_title="Recall", yaxis_title="Precision")

    dist_fig = px.histogram(x=proba, nbins=30, title="Distribuição de probabilidades (classe positiva)")
    dist_fig.update_xaxes(title="p(positiva)")
    dist_fig.update_yaxes(title="contagem")

    metrics = {"roc_auc": roc_auc, "pr_auc": pr_auc, "f1_opt": f1_opt, "thr_opt": thr_opt}
    return model, proba, y_test.to_numpy(), metrics, roc_fig, pr_fig, dist_fig


# ======== NÃO SUPERVISIONADO (RFM + KMeans + Regras) ========

def load_olist_joined(data_dir: str = r"C:\Users\Fernanda\Desktop\CD\data\olist") -> pd.DataFrame:
    """
    Lê Olist localmente, agrega valor do pedido e retorna um dataframe único
    com colunas: order_id, customer_id, order_purchase_timestamp, order_value, product_id (opcional sintético).
    """
    import os
    import numpy as np

    orders_fp   = os.path.join(data_dir, "olist_orders_dataset.csv")
    payments_fp = os.path.join(data_dir, "olist_order_payments_dataset.csv")
    customers_fp= os.path.join(data_dir, "olist_customers_dataset.csv")

    if os.path.exists(orders_fp) and os.path.exists(payments_fp):
        orders = pd.read_csv(orders_fp, parse_dates=["order_purchase_timestamp"], low_memory=False)
        payments = pd.read_csv(payments_fp, low_memory=False)
        # valor total do pedido somando parcelas
        pay_sum = payments.groupby("order_id")["payment_value"].sum().rename("order_value").reset_index()
        df = (orders[["order_id", "customer_id", "order_purchase_timestamp"]]
              .merge(pay_sum, on="order_id", how="left"))

        # garante customer_id válido quando o arquivo de clientes existe
        if os.path.exists(customers_fp) and "customer_id" in pd.read_csv(customers_fp, nrows=1).columns:
            customers = pd.read_csv(customers_fp, usecols=["customer_id"], low_memory=False)
            df = df.merge(customers, on="customer_id", how="inner")

        df = df.dropna(subset=["order_value"]).copy()

        rng = np.random.default_rng(42)
        df["product_id"] = rng.integers(0, 50, len(df))
        return df

    # Fallback sintético caso arquivos não estejam onde esperamos
    return load_olist_joined_synthetic()

def load_olist_joined_synthetic() -> pd.DataFrame:
    import numpy as np
    rng = np.random.default_rng(42)
    n = 3000
    df = pd.DataFrame({
        "order_id": np.arange(n),
        "customer_id": rng.integers(0, 800, n),
        "order_purchase_timestamp": pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        "order_value": rng.gamma(3.0, 50.0, n).round(2),
        "product_id": rng.integers(0, 50, n)
    })
    return df

def rfm_table(orders: pd.DataFrame, id_col: str, date_col: str, value_col: str) -> pd.DataFrame:
    orders = orders.copy()
    orders[date_col] = pd.to_datetime(orders[date_col], errors="coerce")
    orders = orders.dropna(subset=[id_col, date_col, value_col])
    ref_date = orders[date_col].max() + pd.Timedelta(days=1)
    r = (ref_date - orders.groupby(id_col)[date_col].max()).dt.days.rename("recency")
    f = orders.groupby(id_col)[date_col].count().rename("frequency")
    m = orders.groupby(id_col)[value_col].sum().rename("monetary")
    rfm = pd.concat([r, f, m], axis=1).reset_index()
    return rfm

def fit_kmeans(rfm: pd.DataFrame, k: int):
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
    import plotly.express as px

    feats = ["recency", "frequency", "monetary"]
    Z = rfm[feats].fillna(0.0).to_numpy(dtype=float)
    Z = StandardScaler().fit_transform(Z)

    km = KMeans(n_clusters=int(k), random_state=42, n_init="auto")
    labels = km.fit_predict(Z)

    sil = float(silhouette_score(Z, labels)) if len(set(labels)) > 1 else np.nan
    db  = float(davies_bouldin_score(Z, labels)) if len(set(labels)) > 1 else np.nan
    ch  = float(calinski_harabasz_score(Z, labels)) if len(set(labels)) > 1 else np.nan
    metrics = {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch}

    pca = PCA(n_components=2, random_state=42).fit_transform(Z)
    tmp = pd.DataFrame({"pc1": pca[:,0], "pc2": pca[:,1], "cluster": labels})
    scatter = px.scatter(tmp, x="pc1", y="pc2", color=tmp["cluster"].astype(str),
                         title="Clusters em PCA 2D", labels={"color": "cluster"})
    return km, metrics, scatter, labels

def market_basket(orders_small: pd.DataFrame) -> pd.DataFrame:
    # Espera colunas: order_id, product_id
    from mlxtend.frequent_patterns import apriori, association_rules

    basket = (orders_small
              .dropna()
              .astype({"order_id": str, "product_id": str})
              .assign(v=1)
              .pivot_table(index="order_id", columns="product_id", values="v", aggfunc="max", fill_value=0))
    basket = basket.astype(bool)

    freq = apriori(basket, min_support=0.02, use_colnames=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="confidence", min_threshold=0.2)
    if rules.empty:
        return pd.DataFrame()
    out = rules.sort_values(["confidence", "lift"], ascending=False)[["antecedents","consequents","support","confidence","lift"]]
    # humanizar conjuntos
    out["antecedents"] = out["antecedents"].apply(lambda s: ", ".join(sorted(list(s))))
    out["consequents"] = out["consequents"].apply(lambda s: ", ".join(sorted(list(s))))
    return out.reset_index(drop=True)


# ======== REFORÇO (POLÍTICA DE REPOSIÇÃO) ========
# ======== NÃO SUPERVISIONADO (RFM + KMeans + Regras) ========

def load_olist_joined(data_dir: str = r"C:\Users\Fernanda\Desktop\CD\data\olist") -> pd.DataFrame:
    """
    Lê Olist localmente, agrega valor do pedido e retorna um dataframe único
    com colunas: order_id, customer_id, order_purchase_timestamp, order_value, product_id (opcional sintético).
    """
    import os
    import numpy as np

    orders_fp   = os.path.join(data_dir, "olist_orders_dataset.csv")
    payments_fp = os.path.join(data_dir, "olist_order_payments_dataset.csv")
    customers_fp= os.path.join(data_dir, "olist_customers_dataset.csv")

    if os.path.exists(orders_fp) and os.path.exists(payments_fp):
        orders = pd.read_csv(orders_fp, parse_dates=["order_purchase_timestamp"], low_memory=False)
        payments = pd.read_csv(payments_fp, low_memory=False)
        # valor total do pedido somando parcelas
        pay_sum = payments.groupby("order_id")["payment_value"].sum().rename("order_value").reset_index()
        df = (orders[["order_id", "customer_id", "order_purchase_timestamp"]]
              .merge(pay_sum, on="order_id", how="left"))

        # garante customer_id válido quando o arquivo de clientes existe
        if os.path.exists(customers_fp) and "customer_id" in pd.read_csv(customers_fp, nrows=1).columns:
            customers = pd.read_csv(customers_fp, usecols=["customer_id"], low_memory=False)
            df = df.merge(customers, on="customer_id", how="inner")

        # alguns pedidos podem ficar sem valor por falta de pagamento; removemos
        df = df.dropna(subset=["order_value"]).copy()

        # product_id não está diretamente aqui; para permitir regras, criamos um id sintético estável
        # (se quiser usar itens reais, depois podemos ler olist_order_items_dataset.csv)
        rng = np.random.default_rng(42)
        df["product_id"] = rng.integers(0, 50, len(df))
        return df

    # Fallback sintético caso arquivos não estejam onde esperamos
    return load_olist_joined_synthetic()

def load_olist_joined_synthetic() -> pd.DataFrame:
    import numpy as np
    rng = np.random.default_rng(42)
    n = 3000
    df = pd.DataFrame({
        "order_id": np.arange(n),
        "customer_id": rng.integers(0, 800, n),
        "order_purchase_timestamp": pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        "order_value": rng.gamma(3.0, 50.0, n).round(2),
        "product_id": rng.integers(0, 50, n)
    })
    return df

# ======== REFORÇO (POLÍTICA DE REPOSIÇÃO) ========

def load_daily_demand(source: str = "auto",
                      local_path: str | None = None,
                      url: str = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-total-female-births.csv"):
    """
    Carrega a série de demanda para o ambiente de reforço.

    source:
      - "auto": tenta URL real e cai para sintético em caso de falha
      - "url": sempre usa a URL real (lança exceção se falhar)
      - "local": lê um CSV local (1 coluna de demanda), exige local_path
      - "synthetic": gera série sintética estável

    Retorna (df[['demand']], fonte_str)
    """
    import numpy as np
    import pandas as pd
    fonte = None

    if source == "local":
        assert local_path is not None, "Defina local_path para source='local'."
        df = pd.read_csv(local_path)
        # usa a primeira coluna como demanda se não houver nome "demand"
        if "demand" not in df.columns:
            df = df.rename(columns={df.columns[0]: "demand"})
        df["demand"] = pd.to_numeric(df["demand"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
        fonte = f"local: {local_path}"
        return df[["demand"]], fonte
    
    if source == "bike":
        df, fonte = load_bike_sharing_daily()
        return df[["demand"]], fonte

    if source in ("auto", "url"):
        try:
            df = pd.read_csv(url)  # colunas: Date, Births
            if "Births" in df.columns:
                df = df.rename(columns={"Births": "demand"})
            elif "demand" not in df.columns:
                # se for outro layout, usa primeira coluna
                df = df.rename(columns={df.columns[0]: "demand"})
            df["demand"] = pd.to_numeric(df["demand"], errors="coerce").fillna(0).clip(lower=0).round().astype(int)
            fonte = "url"
            return df[["demand"]], fonte
        except Exception:
            if source == "url":
                raise  # se o usuário exigiu URL, propaga o erro

    # synthetic (ou fallback do auto)
    rng = np.random.default_rng(0)
    base = rng.poisson(20, 365).astype(float)
    noise = rng.normal(0, 3, 365)
    demand = np.clip(base + noise, 0, None).round().astype(int)
    fonte = "synthetic"
    return pd.DataFrame({"demand": demand}), fonte

def load_bike_sharing_daily(url: str = "https://raw.githubusercontent.com/danwild/bike-share-prediction/master/Bike-Sharing-Dataset/day.csv"):
    import pandas as pd

    df = pd.read_csv(url)
    if "cnt" not in df.columns:
        raise ValueError("Coluna 'cnt' não encontrada no dataset. Verifique o link da fonte.")
    demand = df["cnt"].astype(int)
    return pd.DataFrame({"demand": demand}), "bike_sharing_uci"

def evaluate_policy(env_cls, demand_series, episodes=100, max_inv=100, lead=1, h=0.1, p=1.0, b=3.0, policy="learned", Q=None, action_fixed=1, quantile=None):
    rng = np.random.default_rng(0)
    rewards, stockouts, served, demanded, end_inv_list, actions_used = [], [], [], [], [], []

    for _ in range(int(episodes)):
        env = env_cls(demand_series, max_inv=int(max_inv), lead=int(lead), h=float(h), p=float(p), b=float(b))
        s = env.reset(); done = False; R = 0.0
        so = 0; sv = 0; dm = 0; inv_snap = []; acts = []
        while not done:
            if policy == "learned" and Q is not None:
                a = int(np.argmax(Q[s]))
            elif policy == "fixed":
                a = int(action_fixed)
            elif policy == "newsvendor":
                # escolhe ação mais próxima do pedido-quantil
                target_qty = int(np.quantile(demand_series, quantile))
                # mapeia target para índice de ação mais próxima
                a = int(np.abs(np.array(env.actions) - target_qty).argmin())
            else:
                a = rng.integers(len(env.actions))

            s_next, r, done = env.step(a)
            # métricas
            # demanda do passo atual:
            d = int(demand_series.iloc[env.t-1])
            inv_before = s + env.actions[a]
            sales = min(inv_before, d)
            stockout = max(0, d - inv_before)
            so += stockout
            sv += sales
            dm += d
            inv_snap.append(s_next)
            acts.append(env.actions[a])

            s = s_next
            R += r

        rewards.append(R)
        stockouts.append(so)
        served.append(sv)
        demanded.append(dm)
        end_inv_list.append(np.mean(inv_snap) if inv_snap else 0)
        actions_used.append(np.mean(acts) if acts else 0)

    # agregados
    rewards_s = pd.Series(rewards)
    so_s = pd.Series(stockouts); sv_s = pd.Series(served); dm_s = pd.Series(demanded)
    level_service = (sv_s / dm_s.replace(0, np.nan)).mean()
    stockout_rate = (so_s / dm_s.replace(0, np.nan)).mean()

    return {
        "rewards": rewards,
        "avg_reward": float(rewards_s.mean()),
        "median_reward": float(rewards_s.median()),
        "p10_reward": float(rewards_s.quantile(0.10)),
        "p90_reward": float(rewards_s.quantile(0.90)),
        "service_level": float(level_service),
        "stockout_rate": float(stockout_rate),
        "avg_end_inventory": float(pd.Series(end_inv_list).mean()),
        "avg_action_qty": float(pd.Series(actions_used).mean())
    }

def newsvendor_quantile(h: float, b: float) -> float:
    return b / (b + h) if (b + h) > 0 else 0.5


@dataclass
class InventoryEnv:
    demand: pd.Series
    max_inv: int = 100
    lead: int = 1
    h: float = 0.1
    p: float = 1.0
    b: float = 3.0

    def __post_init__(self):
        self.inv = min(self.max_inv, int(self.max_inv/2))
        self.t = 0
        # ações discretas simplificadas
        self.actions = np.array([0, int(self.max_inv*0.2), int(self.max_inv*0.4), int(self.max_inv*0.6)], dtype=int)

    def reset(self):
        self.inv = min(self.max_inv, int(self.max_inv/2))
        self.t = 0
        return self.inv

    def step(self, action_idx: int):
        order_qty = int(self.actions[action_idx])
        # chega no próximo passo (lead simplificado)
        inv = min(self.max_inv, self.inv + order_qty)
        d = int(self.demand.iloc[self.t % len(self.demand)])
        sales = min(inv, d)
        end_inv = inv - sales
        stockout = max(0, d - inv)

        reward = self.p * sales - self.h * end_inv - self.b * stockout
        self.inv = end_inv
        self.t += 1
        done = (self.t >= len(self.demand))
        return self.inv, reward, done

def q_learn(env: InventoryEnv, episodes: int = 100, alpha=0.1, gamma=0.95, epsilon=0.2, epsilon_min=0.02, epsilon_decay=0.985):
    n_states = env.max_inv + 1
    n_actions = len(env.actions)
    Q = np.zeros((n_states, n_actions), dtype=float)
    ep_rewards = []

    for _ in range(int(episodes)):
        s = env.reset()
        done = False
        R = 0.0
        while not done:
            if np.random.rand() < epsilon:
                a = np.random.randint(n_actions)
            else:
                a = int(np.argmax(Q[s]))
            s_next, r, done = env.step(a)
            Q[s, a] = Q[s, a] + alpha * (r + gamma * np.max(Q[s_next]) - Q[s, a])
            s = s_next
            R += r
        ep_rewards.append(R)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
    return Q, ep_rewards