import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Herramientas de Machine Learning de tu proyecto
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

# Configuración de la página web
st.set_page_config(page_title="TF - Analítica Predictiva Puente Piedra", layout="wide")

st.title("🚨 Sistema Predictivo de Seguridad Ciudadana - Puente Piedra")
st.subheader("Trabajo Final: Pipeline de Machine Learning & Dashboard de Incidencias")

# ======= 1. PIPELINE DE LIMPIEZA Y AGRUPACIÓN (De tu código) =======
def clasificar_delito(delito):
    delito_str = str(delito).lower()
    if 'robo' in delito_str or 'hurto' in delito_str or 'patrimonio' in delito_str or 'celular' in delito_str or 'asalto' in delito_str:
        return 'Patrimonio'
    elif 'homicidio' in delito_str or 'violencia' in delito_str or 'fisica' in delito_str:
        return 'Vida y Salud'
    elif 'extorsion' in delito_str or 'extorsión' in delito_str:
        return 'Extorsión'
    else:
        return 'Otros'

@st.cache_data # Cacheamos para que no limpie el archivo a cada rato
def transformar_y_limpiar_datos(path_or_file):
    df = pd.read_csv(path_or_file)
    df.columns = df.columns.str.strip().str.lower()
    df = df.drop_duplicates()

    df['descripcion_hecho'] = df['descripcion_hecho'].str.lower().str.strip().fillna('delito no especificado')
    df['ubicacion_detalle'] = df['ubicacion_detalle'].str.lower().str.strip().fillna('ubicacion no especificada')

    # Estandarizar horas
    df['hora_registro'] = df['hora_registro'].fillna('no especificado')
    diccionario_horas = {
        '23:59': 'Noche', 'madrugada': 'Madrugada', 'noche': 'Noche', 'tarde': 'Tarde',
        '22:15': 'Noche', '01:20 am': 'Madrugada', 'mañana': 'Mañana', '03:45': 'Madrugada',
        '15:20': 'Tarde', '20:00 hrs': 'Noche', '10:30 am': 'Mañana', 'no especificado': 'No especificado'
    }
    df['hora_registro'] = df['hora_registro'].str.lower().map(diccionario_horas).fillna('No especificado')

    # Filtrar registros válidos para el modelo (donde sí conocemos el turno)
    df = df[df['hora_registro'] != 'No especificado']

    # Corregir Fechas y días
    df['fecha'] = pd.to_datetime(df['fecha'], format='%d/%m/%Y', errors='coerce')
    dias_traductor = {
        'Monday': 'Lunes', 'Tuesday': 'Martes', 'Wednesday': 'Miércoles',
        'Thursday': 'Jueves', 'Friday': 'Viernes', 'Saturday': 'Sábado', 'Sunday': 'Domingo'
    }
    df['dia_semana'] = df['fecha'].dt.day_name().map(dias_traductor)

    # Normalizar Sectores
    diccionario_sectores = {
        'zapallal centro': 'Zapallal', 'zapallal': 'Zapallal', 'la ensenada': 'La Ensenada',
        'ensanada': 'La Ensenada', 'lomas': 'Lomas de Zapallal', 'lomas de zapallal': 'Lomas de Zapallal',
        'mercado de puente piedra': 'Puente Piedra Centro', 'centro pp': 'Puente Piedra Centro',
        'copacabana': 'Copacabana', 'shangri-la': 'Shangri-La'
    }
    df['ubicacion_sectores'] = df['ubicacion_detalle'].map(diccionario_sectores).fillna('Otros Sectores')

    if 'id_evento' in df.columns:
        df = df.drop(columns=['id_evento'])

    df['tipo_delito_agrupado'] = df['descripcion_hecho'].apply(clasificar_delito)
    return df

# ======= 2. INTERFAZ DE USUARIO (SIDEBAR) =======
st.sidebar.header("📁 Carga de Datos del TF")
archivo_subido = st.sidebar.file_uploader("Sube el CSV 'datos_sucios_puente_piedra_2024.csv':", type=["csv"])

if archivo_subido is not None:
    # Procesar la data con tu lógica del TF
    df_tf = transformar_y_limpiar_datos(archivo_subido)

    # Pestañas principales de tu Trabajo Final
    tab1, tab2, tab3 = st.tabs(["📋 Data Cleaned & EDA", "🔥 Mapas de Calor e IQR", "🤖 Módulo de Predicción IA"])

    # --- PESTAÑA 1: ANALÍTICA Y EXPLORACIÓN ---
    with tab1:
        st.subheader("1. Estado Actual de la Base de Datos Limpia")
        st.write(f"Dimensiones de la matriz limpia: **{df_tf.shape[0]} filas** y **{df_tf.shape[1]} columnas**.")
        st.dataframe(df_tf.head(10))

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Distribución de Delitos Agrupados")
            fig1, ax1 = plt.subplots(figsize=(6, 4))
            sns.countplot(data=df_tf, y='tipo_delito_agrupado', palette='magma', ax=ax1)
            plt.tight_layout()
            st.pyplot(fig1)
        with col2:
            st.markdown("#### Participación de las Franjas Horarias")
            fig2, ax2 = plt.subplots(figsize=(5, 5))
            df_tf['hora_registro'].value_counts().plot.pie(autopct='%1.1f%%', startangle=90, ax=ax2, colors=['#ff9999','#66b3ff','#99ff99','#ffcc99'])
            ax2.set_ylabel('')
            plt.tight_layout()
            st.pyplot(fig2)

    # --- PESTAÑA 2: CRUCES AVANZADOS Y ANOMALÍAS ---
    with tab2:
        st.subheader("2. Densidad de Incidentes por Franja Horaria")
        matriz = pd.crosstab(df_tf['tipo_delito_agrupado'], df_tf['hora_registro'])
        orden_horario = ['Madrugada', 'Mañana', 'Tarde', 'Noche']
        matriz = matriz.reindex(columns=[h for h in orden_horario if h in matriz.columns])

        fig3, ax3 = plt.subplots(figsize=(10, 4))
        sns.heatmap(matriz, annot=True, fmt='d', cmap='Reds', linewidths=1, ax=ax3, cbar_kws={'label': 'Incidentes'})
        plt.tight_layout()
        st.pyplot(fig3)

        st.markdown("---")
        st.subheader("⚠️ Detección de Anomalías en Extorsiones (IQR)")
        conteo_diario = df_tf.groupby(['fecha', 'tipo_delito_agrupado']).size().reset_index(name='CANTIDAD_DIARIA')
        df_extorsion = conteo_diario[conteo_diario['tipo_delito_agrupado'] == 'Extorsión']

        if not df_extorsion.empty:
            Q1 = df_extorsion['CANTIDAD_DIARIA'].quantile(0.25)
            Q3 = df_extorsion['CANTIDAD_DIARIA'].quantile(0.75)
            IQR = Q3 - Q1
            max_threshold = Q3 + 1.5 * IQR

            c1, c2, c3 = st.columns(3)
            c1.metric("Primer Cuartil (Q1)", f"{Q1:.2f} casos/día")
            c2.metric("Tercer Cuartil (Q3)", f"{Q3:.2f} casos/día")
            c3.metric("Límite Superior Atípico (Anomalía)", f"{max_threshold:.2f} casos")
        else:
            st.info("No hay suficientes datos de extorsión para evaluar límites matemáticos.")

    # --- PESTAÑA 3: MACHINE LEARNING (PREDICCIÓN) ---
    with tab3:
        st.subheader("🤖 Predicción del Turno Más Probable del Delito")
        st.write("Esta sección entrena en tiempo real tu modelo de **Regresión Logística** con la configuración de Pipelines de tu Trabajo Final.")

        # Columnas de entrenamiento basadas en tu código
        X = df_tf[['ubicacion_sectores', 'tipo_delito_agrupado', 'dia_semana']].fillna('Otros')
        y = df_tf['hora_registro']

        # Pipeline de preprocesamiento idéntico al tuyo
        cat_features = ['ubicacion_sectores', 'tipo_delito_agrupado', 'dia_semana']
        cat_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        preprocessor = ColumnTransformer(transformers=[
            ('cat', cat_transformer, cat_features)
        ])

        # Crear el pipeline completo con el clasificador
        model_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(max_iter=1000, random_state=42))
        ])

        # Entrenar el modelo
        model_pipeline.fit(X, y)

        st.success("¡Modelo de Regresión Logística entrenado exitosamente con tu Pipeline del TF! 🎉")

        st.markdown("### 🔮 Formulario de Simulación en Tiempo Real")
        st.write("Selecciona los factores del incidente para predecir en qué franja horaria es más propenso a ocurrir:")

        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            input_sector = st.selectbox("Sector de Puente Piedra:", df_tf['ubicacion_sectores'].unique())
        with col_p2:
            input_delito = st.selectbox("Categoría del Hecho:", df_tf['tipo_delito_agrupado'].unique())
        with col_p3:
            input_dia = st.selectbox("Día de la Semana:", ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo'])

        if st.button("🔮 Ejecutar Predicción del Modelo IA", type="primary", use_container_width=True):
            # Formatear la entrada del usuario en un DataFrame
            input_data = pd.DataFrame([{
                'ubicacion_sectores': input_sector,
                'tipo_delito_agrupado': input_delito,
                'dia_semana': input_dia
            }])

            # Realizar predicción y cálculo de probabilidades
            prediccion = model_pipeline.predict(input_data)[0]
            probabilidades = model_pipeline.predict_proba(input_data)[0]
            clases = model_pipeline.classes_

            # Mostrar resultado principal
            st.markdown(f"#### 🎯 El turno estimado de ocurrencia es: **{prediccion}**")

            # Gráfico de probabilidades por turno
            st.markdown("##### Probabilidades detalladas por Franja Horaria:")
            df_probs = pd.DataFrame({'Franja Horaria': clases, 'Probabilidad': probabilidades})
            df_probs = df_probs.sort_values(by='Probabilidad', ascending=False)

            fig4, ax4 = plt.subplots(figsize=(8, 3))
            sns.barplot(data=df_probs, x='Probabilidad', y='Franja Horaria', palette='Blues_r', ax=ax4)
            ax4.set_xlim(0, 1)
            for bar in ax4.patches:
                ax4.annotate(f'{bar.get_width()*100:.1f}%', (bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2), va='center', fontweight='bold')
            st.pyplot(fig4)
else:
    st.info("👋 Brandon, por favor sube el archivo CSV de Puente Piedra en el panel izquierdo para activar la analítica predictiva de tu Trabajo Final.")
