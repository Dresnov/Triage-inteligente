from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Triaje inteligente y riesgo clínico",
    page_icon=":material/emergency:",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent

MAPEO_RIESGO: dict[int, str] = {
    0: "Alto",
    1: "Bajo",
    2: "Medio",
}

COLOR_RIESGO: dict[str, str] = {
    "Alto": "red",
    "Medio": "orange",
    "Bajo": "green",
}

DESCRIPCION_MODELOS: dict[str, tuple[str, str]] = {
    "LogisticRegression": ("Regresión Logística", "Modelo lineal probabilístico"),
    "RandomForestClassifier": ("Random Forest", "Ensamble de árboles en paralelo"),
    "GradientBoostingClassifier": ("Gradient Boosting", "Ensamble secuencial de árboles"),
}


@st.cache_resource
def cargar_artefactos():
    """Carga los 3 modelos entrenados, el escalador y el codificador de género."""
    modelos = {
        "LogisticRegression": joblib.load(BASE_DIR / "modelo_LogisticRegression.joblib"),
        "RandomForestClassifier": joblib.load(BASE_DIR / "modelo_RandomForestClassifier.joblib"),
        "GradientBoostingClassifier": joblib.load(BASE_DIR / "modelo_GradientBoostingClassifier.joblib"),
    }
    scaler = joblib.load(BASE_DIR / "scaler_grupo1.joblib")
    le_genero = joblib.load(BASE_DIR / "le_genero_grupo1.joblib")
    return modelos, scaler, le_genero


modelos, scaler, le_genero = cargar_artefactos()
opciones_genero = list(le_genero.classes_)

st.title("Triaje inteligente y riesgo clínico")
st.caption("Red de clínicas Salud Integral · Grupo 1 · Evaluación simultánea con 3 modelos")

with st.sidebar:
    st.header("Signos vitales del paciente")
    with st.form("form_triaje"):
        edad = st.slider(
            "Edad (años)",
            min_value=1,
            max_value=110,
            value=45,
            step=1,
            key="edad",
        )
        genero = st.segmented_control(
            "Género",
            options=opciones_genero,
            default="F" if "F" in opciones_genero else opciones_genero[0],
            width="stretch",
            key="genero",
        )
        imc = st.number_input(
            "IMC (kg/m²)",
            min_value=10.0,
            max_value=70.0,
            value=25.0,
            step=0.1,
            format="%.1f",
            key="imc",
        )
        hipertension = st.checkbox("Hipertensión", value=False, key="hipertension")
        diabetes = st.checkbox("Diabetes", value=False, key="diabetes")
        presion_sistolica = st.number_input(
            "Presión sistólica (mmHg)",
            min_value=60,
            max_value=260,
            value=120,
            step=1,
            key="presion_sistolica",
        )
        presion_diastolica = st.number_input(
            "Presión diastólica (mmHg)",
            min_value=40,
            max_value=160,
            value=80,
            step=1,
            key="presion_diastolica",
        )
        nivel_glucosa = st.number_input(
            "Nivel de glucosa (mg/dL)",
            min_value=40.0,
            max_value=500.0,
            value=95.0,
            step=1.0,
            format="%.1f",
            key="nivel_glucosa",
        )
        submitted = st.form_submit_button(
            "Evaluar riesgo clínico",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )

if genero is None:
    st.warning(
        "Seleccione una opción de género (`F` o `M`) en la barra lateral y vuelva a enviar el formulario.",
        title="Género requerido",
        icon=":material/warning:",
    )
    st.stop()

if submitted:
    st.toast("Evaluación clínica actualizada con los 3 modelos.", icon=":material/check_circle:")

genero_codificado = int(le_genero.transform([genero])[0])
columnas_modelo = list(scaler.feature_names_in_)

entrada_df = pd.DataFrame(
    [
        {
            "edad": edad,
            "genero": genero_codificado,
            "imc": imc,
            "hipertension": int(hipertension),
            "diabetes": int(diabetes),
            "presion_sistolica": presion_sistolica,
            "presion_diastolica": presion_diastolica,
            "nivel_glucosa": nivel_glucosa,
        }
    ]
)[columnas_modelo]

entrada_escalada = scaler.transform(entrada_df)

with st.container(border=True):
    st.subheader("Resumen del paciente evaluado")
    resumen_cols = st.columns(4)
    resumen_cols[0].metric("Edad / Género", f"{edad} años · {genero}")
    resumen_cols[1].metric("Presión arterial", f"{presion_sistolica}/{presion_diastolica} mmHg")
    resumen_cols[2].metric("Glucosa / IMC", f"{nivel_glucosa:.1f} mg/dL · {imc:.1f}")
    antecedentes = []
    if hipertension:
        antecedentes.append("Hipertensión")
    if diabetes:
        antecedentes.append("Diabetes")
    resumen_cols[3].metric(
        "Antecedentes",
        ", ".join(antecedentes) if antecedentes else "Sin antecedentes",
    )

st.subheader("Predicción simultánea de modelos")

resultados: list[dict] = []
for nombre_clave, modelo in modelos.items():
    pred_codigo = int(modelo.predict(entrada_escalada)[0])
    probabilidades = modelo.predict_proba(entrada_escalada)[0]
    clases = [int(c) for c in modelo.classes_]

    prob_por_nivel = {
        MAPEO_RIESGO[clase]: float(prob) * 100.0
        for clase, prob in zip(clases, probabilidades)
    }
    nivel_predicho = MAPEO_RIESGO[pred_codigo]
    certeza = prob_por_nivel[nivel_predicho]

    resultados.append(
        {
            "clave": nombre_clave,
            "nivel": nivel_predicho,
            "certeza": certeza,
            "probabilidades": prob_por_nivel,
        }
    )

columnas_modelos = st.columns(3)
for col, resultado in zip(columnas_modelos, resultados):
    titulo_modelo, subtitulo_modelo = DESCRIPCION_MODELOS[resultado["clave"]]
    nivel = resultado["nivel"]
    certeza = resultado["certeza"]
    color_badge = COLOR_RIESGO[nivel]

    with col.container(border=True, height="stretch"):
        st.markdown(f"### {titulo_modelo}")
        st.caption(f"{resultado['clave']} · {subtitulo_modelo}")
        st.badge(f"Riesgo {nivel}", color=color_badge)
        st.metric(
            label="Nivel de riesgo predicho",
            value=nivel,
            delta=f"{certeza:.1f}% de certeza",
            delta_color="off",
        )
        st.divider()
        st.caption("Distribución de probabilidades")
        for etiqueta in ("Alto", "Medio", "Bajo"):
            valor_pct = resultado["probabilidades"].get(etiqueta, 0.0)
            st.progress(
                min(max(valor_pct / 100.0, 0.0), 1.0),
                text=f"{etiqueta}: {valor_pct:.1f}%",
            )

st.subheader("Protocolo Preventivo")

niveles_predichos = [r["nivel"] for r in resultados]
modelos_alto = [DESCRIPCION_MODELOS[r["clave"]][0] for r in resultados if r["nivel"] == "Alto"]
modelos_medio = [DESCRIPCION_MODELOS[r["clave"]][0] for r in resultados if r["nivel"] == "Medio"]

if "Alto" in niveles_predichos:
    st.error(
        (
            f"Se detectó riesgo **Alto** según: {', '.join(modelos_alto)}.\n\n"
            "- Activar atención médica inmediata y notificar al equipo de enfermería de turno.\n"
            "- Asignar prioridad máxima en sala de triaje y realizar monitoreo continuo de signos vitales.\n"
            "- Verificar presión arterial, glucemia capilar y antecedentes metabólicos de forma urgente."
        ),
        title="Alerta roja: Atención médica inmediata (Riesgo Alto)",
        icon=":material/emergency:",
    )
elif "Medio" in niveles_predichos:
    st.warning(
        (
            f"Se detectó riesgo **Medio** según: {', '.join(modelos_medio)} (sin predicciones de riesgo Alto).\n\n"
            "- Ubicar al paciente en observación prioritaria y programar valoración médica pronta.\n"
            "- Repetir toma de presión arterial y control de glucosa antes de la consulta.\n"
            "- Reforzar medidas preventivas y seguimiento clínico ambulatorio."
        ),
        title="Alerta amarilla: Vigilancia prioritaria (Riesgo Medio)",
        icon=":material/warning:",
    )
else:
    st.success(
        (
            "Los 3 modelos coinciden en riesgo **Bajo**.\n\n"
            "- Continuar con el flujo estándar de consulta externa.\n"
            "- Brindar recomendaciones preventivas de alimentación, actividad física y control periódico.\n"
            "- Registrar signos vitales basales en el historial clínico."
        ),
        title="Alerta verde: Riesgo clínico Bajo",
        icon=":material/check_circle:",
    )
