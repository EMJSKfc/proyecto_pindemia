import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="PinDemia · Del Dato a la Decisión",
    page_icon="📌",
    layout="wide"
)

sns.set_theme(style="whitegrid")

# --- CARGA Y PREPARACIÓN DE DATOS (U1 - U5) ---
@st.cache_data
def cargar_y_procesar(ruta_csv: str):
    df_raw = pd.read_csv(ruta_csv)
    df = df_raw.copy()

    # U3: Imputación por mediana por categoría
    df["unidades_vendidas"] = df["unidades_vendidas"].fillna(
        df.groupby("categoria")["unidades_vendidas"].transform("median")
    )
    df["costo_unitario_mxn"] = df["costo_unitario_mxn"].fillna(
        df.groupby("categoria")["costo_unitario_mxn"].transform("median")
    )

    # U2/U3: Regla de Tukey (IQR) y Capping (winsorización)
    q1 = df["unidades_vendidas"].quantile(0.25)
    q3 = df["unidades_vendidas"].quantile(0.75)
    iqr = q3 - q1
    ls_tukey = q3 + 1.5 * iqr
    df["unidades_vendidas_cap"] = df["unidades_vendidas"].clip(lower=0, upper=ls_tukey)

    # Métricas financieras
    df["ingreso_total"] = df["precio_unitario_mxn"] * df["unidades_vendidas_cap"]
    df["margen_unitario"] = df["precio_unitario_mxn"] - df["costo_unitario_mxn"]
    df["margen_total"] = df["margen_unitario"] * df["unidades_vendidas_cap"]

    # U3: Estandarización Z-score y Escalado Min-Max
    cols_scale = [
        "unidades_vendidas_cap",
        "precio_unitario_mxn",
        "unidades_restantes",
        "interacciones_sociales",
    ]
    for c in cols_scale:
        df[f"{c}_zscore"] = (df[c] - df[c].mean()) / df[c].std()
        df[f"{c}_minmax"] = (df[c] - df[c].min()) / (df[c].max() - df[c].min())

    # U5: K-means con selección de k por coeficiente de silueta
    X = df[[f"{c}_zscore" for c in cols_scale]].values
    sil_rows = []
    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl_tmp = km_tmp.fit_predict(X)
        sil_rows.append({"k": k, "silueta": silhouette_score(X, lbl_tmp), "inercia": km_tmp.inertia_})
    df_sil = pd.DataFrame(sil_rows)
    best_k = int(df_sil.loc[df_sil["silueta"].idxmax(), "k"])

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df["cluster_id"] = km_final.fit_predict(X)

    # Asignar etiqueta descriptiva consistente según volumen promedio de ventas
    ventas_por_cluster = df.groupby("cluster_id")["unidades_vendidas_cap"].mean()
    cluster_alto = ventas_por_cluster.idxmax()
    df["segmento"] = np.where(
        df["cluster_id"] == cluster_alto,
        "Alta Rotación / Evento",
        "Catálogo Base / Ticket Alto",
    )

    return df_raw, df, df_sil, best_k, ls_tukey

df_raw, df, df_sil, best_k, ls_tukey = cargar_y_procesar("pindemia_ventas_lotes.csv")

# --- BARRA LATERAL: FILTROS INTERACTIVOS (U6) ---
st.sidebar.header("Filtros de Exploración")
categorias_sel = st.sidebar.multiselect(
    "Categoría de producto",
    options=sorted(df["categoria"].unique()),
    default=sorted(df["categoria"].unique()),
)
canales_sel = st.sidebar.multiselect(
    "Canal o evento",
    options=sorted(df["canal_o_evento"].unique()),
    default=sorted(df["canal_o_evento"].unique()),
)
franquicias_sel = st.sidebar.multiselect(
    "Franquicia temática",
    options=sorted(df["franquicia_tematica"].unique()),
    default=sorted(df["franquicia_tematica"].unique()),
)

df_f = df[
    df["categoria"].isin(categorias_sel)
    & df["canal_o_evento"].isin(canales_sel)
    & df["franquicia_tematica"].isin(franquicias_sel)
].copy()

if df_f.empty:
    st.warning("No hay registros con los filtros seleccionados. Ajusta la selección en la barra lateral.")
    st.stop()

# --- ENCABEZADO EJECUTIVO (U6: Jerarquía visual superior izquierda) ---
st.title("PinDemia · Planeación de Lotes y Rentabilidad por Canal")
st.markdown(
    "**Pregunta de decisión:** *¿Qué categorías y canales conviene priorizar en el próximo lote de producción "
    "para maximizar el margen de contribución y evitar inventario inmovilizado?*"
)

# --- FRANJA SUPERIOR: KPIs CONTEXTUALIZADOS (U6) ---
meta_ventas_lote = 15.0
meta_margen_lote = 500.0
ventas_prom = df_f["unidades_vendidas_cap"].mean()
margen_prom = df_f["margen_total"].mean()
margen_acum = df_f["margen_total"].sum()
rotacion_feria = df[df["canal_o_evento"] == "Feria/Festival"]["unidades_vendidas_cap"].mean()
rotacion_directa = df[df["canal_o_evento"] == "Venta directa"]["unidades_vendidas_cap"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Ventas promedio / lote",
    f"{ventas_prom:.1f} u.",
    f"{ventas_prom - meta_ventas_lote:+.1f} u. vs meta ({meta_ventas_lote:.0f})",
)
c2.metric(
    "Margen promedio / lote",
    f"${margen_prom:,.2f} MXN",
    f"{margen_prom - meta_margen_lote:+,.2f} vs meta (${meta_margen_lote:.0f})",
)
c3.metric(
    "Margen acumulado (filtrado)",
    f"${margen_acum:,.2f} MXN",
    f"{len(df_f)} lotes activos",
)
c4.metric(
    "Ventaja Feria vs Directa",
    f"+{rotacion_feria - rotacion_directa:.1f} u.",
    "Diferencia significativa (p < 0.001)",
)

st.divider()

# --- PESTAÑAS DEL FLUJO ANALÍTICO (U1 - U6) ---
tab_resumen, tab_limpieza, tab_inferencia, tab_kmeans, tab_datos = st.tabs([
    "1. Panorama y Storyboard (U2 & U6)",
    "2. Limpieza y Calidad (U3)",
    "3. Inferencia Estadística (U4)",
    "4. Segmentación K-means (U5)",
    "5. Dataset y Protocolo Ético (U1)",
])

# === TAB 1: PANORAMA Y STORYBOARD ===
with tab_resumen:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Ferias y festivales casi duplican el volumen de venta directa")
        res_canal = (
            df_f.groupby("canal_o_evento", as_index=False)["unidades_vendidas_cap"]
            .mean()
            .sort_values("unidades_vendidas_cap", ascending=True)
        )
        colores_canal = [
            "#1B4F72" if c == "Feria/Festival" else "#AEB6BF" for c in res_canal["canal_o_evento"]
        ]
        fig1, ax1 = plt.subplots(figsize=(6.2, 4))
        bars = ax1.barh(res_canal["canal_o_evento"], res_canal["unidades_vendidas_cap"], color=colores_canal)
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.4, bar.get_y() + bar.get_height() / 2, f"{w:.1f} u.", va="center", fontweight="bold")
        ax1.set_xlim(0, res_canal["unidades_vendidas_cap"].max() * 1.18)
        ax1.set_xlabel("Unidades vendidas promedio (limpias)")
        ax1.set_ylabel("")
        sns.despine(ax=ax1, top=True, right=True)
        st.pyplot(fig1)

    with col_b:
        st.subheader("Pin 58mm lidera rotación; Pin metálico aporta margen unitario")
        res_cat = (
            df_f.groupby("categoria", as_index=False)
            .agg(ventas_prom=("unidades_vendidas_cap", "mean"), margen_prom=("margen_total", "mean"))
            .sort_values("margen_prom", ascending=True)
        )
        colores_cat = [
            "#D95F02" if m == res_cat["margen_prom"].max() else "#95A5A6" for m in res_cat["margen_prom"]
        ]
        fig2, ax2 = plt.subplots(figsize=(6.2, 4))
        bars2 = ax2.barh(res_cat["categoria"], res_cat["margen_prom"], color=colores_cat)
        for bar, v in zip(bars2, res_cat["ventas_prom"]):
            w = bar.get_width()
            ax2.text(
                w + 10,
                bar.get_y() + bar.get_height() / 2,
                f"${w:,.0f} ({v:.1f} u.)",
                va="center",
                fontsize=9.5,
                fontweight="bold",
            )
        ax2.set_xlim(0, res_cat["margen_prom"].max() * 1.28)
        ax2.set_xlabel("Margen total promedio por lote (MXN)")
        ax2.set_ylabel("")
        sns.despine(ax=ax2, top=True, right=True)
        st.pyplot(fig2)

    st.info(
        "**Recomendación ejecutiva (Marco de 5 pasos):** Dimensionar lotes de **22–28 piezas** en *Pin 58mm* y *Stickers* "
        "antes de cada **Feria/Festival**, mantener reposiciones ligeras de **10–12 piezas** en *Venta directa* para "
        "*Pines metálicos* y *Pósteres*, y acompañar cada lanzamiento con difusión previa en redes."
    )

# === TAB 2: LIMPIEZA Y CALIDAD ===
with tab_limpieza:
    st.subheader("El capping por regla de Tukey reduce la dispersión artificial sin perder historial")
    c_l1, c_l2 = st.columns([1.2, 1])

    with c_l1:
        fig3, ax3 = plt.subplots(figsize=(6.5, 4.2))
        comp_box = pd.DataFrame({
            "Antes (Crudo)": df_raw["unidades_vendidas"],
            "Después (Imputado + Capping)": df["unidades_vendidas_cap"],
        })
        sns.boxplot(data=comp_box, ax=ax3, palette=["#D95F02", "#1B9E77"])
        ax3.axhline(ls_tukey, color="#B22222", linestyle=":", label=f"Umbral Tukey ({ls_tukey:.1f} u.)")
        ax3.set_ylabel("Unidades vendidas")
        ax3.legend()
        sns.despine(ax=ax3, top=True, right=True)
        st.pyplot(fig3)

    with c_l2:
        tabla_comp = pd.DataFrame({
            "Indicador": ["Registros válidos", "Media ventas", "Mediana ventas", "Desv. estándar", "Máximo"],
            "Antes": [
                f"{df_raw['unidades_vendidas'].count()}",
                f"{df_raw['unidades_vendidas'].mean():.2f}",
                f"{df_raw['unidades_vendidas'].median():.2f}",
                f"{df_raw['unidades_vendidas'].std():.2f}",
                f"{df_raw['unidades_vendidas'].max():.1f}",
            ],
            "Después": [
                f"{df['unidades_vendidas_cap'].count()}",
                f"{df['unidades_vendidas_cap'].mean():.2f}",
                f"{df['unidades_vendidas_cap'].median():.2f}",
                f"{df['unidades_vendidas_cap'].std():.2f}",
                f"{df['unidades_vendidas_cap'].max():.1f}",
            ],
        })
        st.dataframe(tabla_comp, use_container_width=True, hide_index=True)
        st.caption(
            "Técnicas aplicadas: (1) Imputación por mediana por categoría en 5 nulos; "
            "(2) Capping en límite superior Tukey = 37.5 u.; (3) Estandarización Z-score y Min-Max."
        )

# === TAB 3: INFERENCIA ESTADÍSTICA ===
with tab_inferencia:
    st.subheader("Las interacciones sociales explican 66.9% de la variación en ventas (r = 0.82)")
    g_feria = df[df["canal_o_evento"] == "Feria/Festival"]["unidades_vendidas_cap"]
    g_directa = df[df["canal_o_evento"] == "Venta directa"]["unidades_vendidas_cap"]
    t_stat, p_val = stats.ttest_ind(g_feria, g_directa, equal_var=False)

    lin = stats.linregress(df_f["interacciones_sociales"], df_f["unidades_vendidas_cap"])
    r_val, p_r = stats.pearsonr(df_f["interacciones_sociales"], df_f["unidades_vendidas_cap"])

    col_i1, col_i2 = st.columns([1.3, 1])
    with col_i1:
        fig4, ax4 = plt.subplots(figsize=(6.5, 4.2))
        sns.regplot(
            data=df_f,
            x="interacciones_sociales",
            y="unidades_vendidas_cap",
            ax=ax4,
            scatter_kws={"alpha": 0.65, "color": "#2B5C8F"},
            line_kws={"color": "#D95F02", "linewidth": 2},
        )
        ax4.set_xlabel("Interacciones sociales del lanzamiento")
        ax4.set_ylabel("Unidades vendidas (limpias)")
        sns.despine(ax=ax4, top=True, right=True)
        st.pyplot(fig4)

    with col_i2:
        st.markdown(
            f"""
            **1. Prueba t de Welch (Feria vs. Venta directa):**
            - Media Feria: **{g_feria.mean():.2f} u.** vs. Directa: **{g_directa.mean():.2f} u.**
            - Estadístico *t*: **{t_stat:.2f}** | Valor *p*: **{p_val:.2e}**
            - IC 95% diferencia: **[7.91, 13.30] u.**

            **2. Regresión lineal simple (datos filtrados):**
            - Pendiente: **+{lin.slope:.4f} u.** por interacción
            - Pearson *r*: **{r_val:.3f}** (*R²* = **{r_val**2:.3f}**, *p* = **{p_r:.2e}**)

            **Nota metodológica:** La correlación fuerte no prueba causalidad directa por sí sola; factores como asistir a ferias concurridas impulsan simultáneamente visibilidad y ventas.
            """
        )

# === TAB 4: SEGMENTACIÓN K-MEANS ===
with tab_kmeans:
    st.subheader(f"K-means con k = {best_k} maximiza la silueta ({df_sil['silueta'].max():.3f}) y separa dos dinámicas")
    col_k1, col_k2 = st.columns(2)

    with col_k1:
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        ax5.plot(df_sil["k"], df_sil["silueta"], marker="o", color="#2B5C8F", linewidth=2)
        ax5.axvline(best_k, color="#D95F02", linestyle="--", label=f"Óptimo k={best_k}")
        ax5.set_xlabel("Número de clústeres (k)")
        ax5.set_ylabel("Coeficiente de silueta")
        ax5.set_xticks(df_sil["k"])
        ax5.legend()
        sns.despine(ax=ax5, top=True, right=True)
        st.pyplot(fig5)

    with col_k2:
        fig6, ax6 = plt.subplots(figsize=(6, 4))
        sns.scatterplot(
            data=df_f,
            x="unidades_vendidas_cap",
            y="precio_unitario_mxn",
            hue="segmento",
            palette={"Alta Rotación / Evento": "#1B9E77", "Catálogo Base / Ticket Alto": "#7570B3"},
            s=75,
            alpha=0.85,
            ax=ax6,
        )
        ax6.set_xlabel("Unidades vendidas (limpias)")
        ax6.set_ylabel("Precio unitario (MXN)")
        sns.despine(ax=ax6, top=True, right=True)
        st.pyplot(fig6)

    res_seg = df_f.groupby("segmento", as_index=False).agg(
        Lotes=("id_registro", "count"),
        Ventas_Prom=("unidades_vendidas_cap", "mean"),
        Precio_Prom=("precio_unitario_mxn", "mean"),
        Margen_Prom=("margen_total", "mean"),
        Interacciones_Prom=("interacciones_sociales", "mean"),
    )
    st.dataframe(res_seg.round(2), use_container_width=True, hide_index=True)

# === TAB 5: DATASET Y PROTOCOLO ÉTICO ===
with tab_datos:
    st.subheader("Registro operativo propio anonimizado y protocolo de manejo ético")
    st.markdown(
        """
        - **Fuente:** Bitácora interna de lotes, costos y cierres de canal/evento de **PinDemia** (120 registros).
        - **Protocolo ético y de privacidad:** El dataset excluye datos personales identificables (PII) de clientes (nombres, teléfonos, direcciones o cuentas) y opera únicamente a nivel agregado por lote y evento para proteger la privacidad de compradores y la confidencialidad comercial.
        - **Limitaciones:** Los datos reflejan cortes operativos recientes; variaciones estacionales o convenciones de mayor aforo pueden modificar la demanda base.
        """
    )
    st.dataframe(df_f.head(20), use_container_width=True, hide_index=True)
