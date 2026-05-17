import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)

#  CONFIGURATION 
st.set_page_config(
    page_title="analyse de maladie cardiaque",
    layout="wide",
    initial_sidebar_state="expanded"
)

#  STYLE CSS 
st.markdown("""
<style>
    .main-header {
        font-size: 2.6rem;
        background: linear-gradient(90deg, #ff4b4b, #c81d25);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #ffe5e5 100%);
        padding: 1.2rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(200,29,37,0.15);
        border-left: 5px solid #c81d25;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #fff5f5;
        border-radius: 8px 8px 0 0;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #c81d25 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

#  CHARGEMENT DES DONNÉES 
@st.cache_data
def load_data():
    df = pd.read_csv("heartdisease.csv")
    # Renommage des colonnes pour clarté
    df.columns = [c.strip() for c in df.columns]
    return df

@st.cache_data
def preprocess_data(df):
    """Nettoyage : remplacer les 0 aberrants pour cholesterol et resting bp s par la médiane."""
    df_clean = df.copy()
    # Cholesterol = 0 est aberrant
    median_chol = df_clean.loc[df_clean['cholesterol'] > 0, 'cholesterol'].median()
    df_clean.loc[df_clean['cholesterol'] == 0, 'cholesterol'] = median_chol
    # Resting BP = 0 est aberrant
    median_bp = df_clean.loc[df_clean['resting bp s'] > 0, 'resting bp s'].median()
    df_clean.loc[df_clean['resting bp s'] == 0, 'resting bp s'] = median_bp
    return df_clean

# Mappings interprétatifs
SEX_MAP = {0: "Femme", 1: "Homme"}
CP_MAP = {1: "Angine typique", 2: "Angine atypique", 3: "Douleur non-angineuse", 4: "Asymptomatique"}
FBS_MAP = {0: "≤ 120 mg/dl", 1: "> 120 mg/dl"}
ECG_MAP = {0: "Normal", 1: "Anomalie ST-T", 2: "Hypertrophie VG"}
EXANG_MAP = {0: "Non", 1: "Oui"}
SLOPE_MAP = {0: "Inconnu", 1: "Ascendante", 2: "Plate", 3: "Descendante"}
TARGET_MAP = {0: "Sain", 1: "Malade"}

df = load_data()
df_clean = preprocess_data(df)

#  SIDEBAR 
with st.sidebar:
    st.markdown("##  Heart Disease App")
    st.markdown("---")
    page = st.radio(
        " Navigation",
        [" Accueil", " Exploration", " Visualisations",
         " Analyse Bivariée", " Modélisation ML", " Prédiction Patient"]
    )
    
    

#  PAGE 1 : ACCUEIL 
if page == " Accueil":
    st.markdown('<div class="main-header"> Heart Disease Analytics Platform</div>', unsafe_allow_html=True)
    st.markdown("### Plateforme interactive d'analyse et de prédiction des maladies cardiaques")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("👥 Patients", f"{df.shape[0]:,}")
    with col2:
        st.metric(" Variables", df.shape[1])
    with col3:
        malades = (df['target'] == 1).sum()
        st.metric("💔 Malades", f"{malades} ({malades/len(df)*100:.1f}%)")
    with col4:
        sains = (df['target'] == 0).sum()
        st.metric("💚 Sains", f"{sains} ({sains/len(df)*100:.1f}%)")

    st.markdown("---")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("###  Objectifs de l'application")
        st.markdown("""
        -  Explorer le jeu de données et comprendre sa structure
        -  Visualiser les distributions des variables cliniques
        -  Analyser les corrélations entre facteurs de risque et maladie
        -  Modéliser la prédiction via plusieurs algorithmes ML
        -  Prédire le risque cardiaque d'un patient en temps réel
        """)

        st.markdown("###  Description des variables")
        var_desc = pd.DataFrame({
            "Variable": ["age", "sex", "chest pain type", "resting bp s", "cholesterol",
                         "fasting blood sugar", "resting ecg", "max heart rate",
                         "exercise angina", "oldpeak", "ST slope", "target"],
            "Description": [
                "Âge du patient (années)",
                "Sexe (0=F, 1=H)",
                "Type de douleur thoracique (1-4)",
                "Tension artérielle au repos (mmHg)",
                "Cholestérol sérique (mg/dl)",
                "Glycémie à jeun > 120 mg/dl (0/1)",
                "Résultats ECG au repos (0-2)",
                "Fréquence cardiaque maximale",
                "Angine induite par l'effort (0/1)",
                "Dépression ST induite par l'effort",
                "Pente du segment ST à l'effort",
                "Cible : 0=Sain, 1=Malade"
            ]
        })
        st.dataframe(var_desc, use_container_width=True, hide_index=True)

    with col2:
        fig = go.Figure(data=[go.Pie(
            labels=['Sain', 'Malade'],
            values=[(df['target']==0).sum(), (df['target']==1).sum()],
            hole=.5,
            marker=dict(colors=['#2ecc71', '#e74c3c'])
        )])
        fig.update_layout(title="Répartition de la cible", height=350)
        st.plotly_chart(fig, use_container_width=True)

#   EXPLORATION 
elif page == " Exploration":
    st.markdown('<div class="main-header"> Exploration des Données</div>', unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([" Aperçu", " Statistiques", " Qualité des données", " Filtres"])

    with tab1:
        st.subheader("Aperçu du jeu de données")
        n_rows = st.slider("Nombre de lignes à afficher", 5, 100, 10)
        st.dataframe(df.head(n_rows), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("Dimensions :")
            st.write(f"- Lignes : `{df.shape[0]}`")
            st.write(f"- Colonnes : `{df.shape[1]}`")
        with col2:
            st.markdown("Types de données :")
            dtype_counts = df.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                st.write(f"- `{dtype}` : {count} colonnes")

    with tab2:
        st.subheader("Statistiques descriptives")
        st.dataframe(df.describe().style.background_gradient(cmap='Reds'), use_container_width=True)

        st.subheader("Distribution par groupe (sain vs malade)")
        st.dataframe(
            df.groupby('target').agg(['mean', 'median', 'std']).round(2),
            use_container_width=True
        )

    with tab3:
        st.subheader("Analyse de la qualité des données")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("Valeurs manquantes :")
            missing = df.isnull().sum()
            if missing.sum() == 0:
                st.success(" Aucune valeur manquante ")
            else:
                st.dataframe(missing[missing > 0])

            st.markdown("Doublons :")
            dup = df.duplicated().sum()
            st.write(f"Nombre de doublons : `{dup}`")

        with col2:
            st.markdown("Valeurs aberrantes  :")
            zero_chol = (df['cholesterol'] == 0).sum()
            zero_bp = (df['resting bp s'] == 0).sum()
            st.write(f"- Cholestérol = 0 : `{zero_chol}` patients (anormal)")
            st.write(f"- Tension = 0 : `{zero_bp}` patients (anormal)")

    with tab4:
        st.subheader(" Filtrage")
        col1, col2, col3 = st.columns(3)
        with col1:
            age_range = st.slider("Âge", int(df.age.min()), int(df.age.max()),
                                  (int(df.age.min()), int(df.age.max())))
        with col2:
            sex_filter = st.multiselect("Sexe", options=[0, 1],
                                        default=[0, 1],
                                        format_func=lambda x: SEX_MAP[x])
        with col3:
            target_filter = st.multiselect("Statut", options=[0, 1],
                                           default=[0, 1],
                                           format_func=lambda x: TARGET_MAP[x])

        filtered = df[(df.age.between(*age_range)) &
                      (df.sex.isin(sex_filter)) &
                      (df.target.isin(target_filter))]
        st.write(f"{len(filtered)} patients correspondent aux critères.")
        st.dataframe(filtered, use_container_width=True)

#  PAGE 3 : VISUALISATIONS 
elif page == " Visualisations":
    st.markdown('<div class="main-header"> Visualisations Univariées</div>', unsafe_allow_html=True)

    numeric_cols = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
    cat_cols = ['sex', 'chest pain type', 'fasting blood sugar', 'resting ecg',
                'exercise angina', 'ST slope']

    tab1, tab2 = st.tabs([" Variables numériques", " Variables catégorielles"])

    with tab1:
        col_choice = st.selectbox("Choisir une variable numérique", numeric_cols)
        col1, col2 = st.columns(2)
        with col1:
            fig = px.histogram(df_clean, x=col_choice, nbins=30, color_discrete_sequence=['#c81d25'],
                               marginal="box", title=f"Distribution de {col_choice}")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.box(df_clean, y=col_choice, color=df_clean['target'].map(TARGET_MAP),
                         color_discrete_map={'Sain': '#2ecc71', 'Malade': '#e74c3c'},
                         title=f"Boxplot de {col_choice} par statut")
            st.plotly_chart(fig, use_container_width=True)

        # Stats
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Moyenne", f"{df_clean[col_choice].mean():.2f}")
        c2.metric("Médiane", f"{df_clean[col_choice].median():.2f}")
        c3.metric("Min", f"{df_clean[col_choice].min():.2f}")
        c4.metric("Max", f"{df_clean[col_choice].max():.2f}")

    with tab2:
        cat_choice = st.selectbox("Choisir une variable catégorielle", cat_cols)
        mapping = {'sex': SEX_MAP, 'chest pain type': CP_MAP, 'fasting blood sugar': FBS_MAP,
                   'resting ecg': ECG_MAP, 'exercise angina': EXANG_MAP, 'ST slope': SLOPE_MAP}

        df_viz = df_clean.copy()
        df_viz[cat_choice] = df_viz[cat_choice].map(mapping[cat_choice])

        col1, col2 = st.columns(2)
        with col1:
            counts = df_viz[cat_choice].value_counts().reset_index()
            counts.columns = [cat_choice, 'count']
            fig = px.pie(counts, values='count', names=cat_choice, hole=0.4,
                         title=f"Répartition : {cat_choice}",
                         color_discrete_sequence=px.colors.sequential.Reds_r)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            cross = pd.crosstab(df_viz[cat_choice], df_viz['target'].map(TARGET_MAP))
            fig = px.bar(cross, barmode='group',
                         color_discrete_map={'Sain': '#2ecc71', 'Malade': '#e74c3c'},
                         title=f"{cat_choice} vs Statut cardiaque")
            st.plotly_chart(fig, use_container_width=True)

#  PAGE 4 : ANALYSE BIVARIÉE 
elif page == " Analyse Bivariée":
    st.markdown('<div class="main-header"> Analyse Bivariée & Corrélations</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([" Matrice de corrélation", " Scatter plots", " Analyse croisée"])

    with tab1:
        st.subheader("Matrice de corrélation de Pearson")
        corr = df_clean.corr()
        fig = px.imshow(corr, text_auto='.2f', aspect="auto",
                        color_continuous_scale='RdBu_r', zmin=-1, zmax=1)
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader(" variables corrélées avec la cible ")
        target_corr = corr['target'].drop('target').abs().sort_values(ascending=False)
        fig = px.bar(x=target_corr.values, y=target_corr.index, orientation='h',
                     color=target_corr.values, color_continuous_scale='Reds',
                     labels={'x': 'Corrélation absolue', 'y': 'Variable'})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        numeric_cols = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']
        with col1:
            x_var = st.selectbox("Variable X", numeric_cols, index=0)
        with col2:
            y_var = st.selectbox("Variable Y", numeric_cols, index=3)

        fig = px.scatter(df_clean, x=x_var, y=y_var,
                         color=df_clean['target'].map(TARGET_MAP),
                         color_discrete_map={'Sain': '#2ecc71', 'Malade': '#e74c3c'},
                         trendline="ols", opacity=0.6,
                         title=f"{x_var} vs {y_var}")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("Analyse croisée par groupe")
        col1, col2 = st.columns(2)
        with col1:
            group_var = st.selectbox("Variable de groupement",
                                     ['sex', 'chest pain type', 'exercise angina', 'ST slope'])
        with col2:
            metric_var = st.selectbox("Variable mesurée",
                                      ['age', 'cholesterol', 'max heart rate', 'oldpeak', 'resting bp s'])

        fig = px.violin(df_clean, x=group_var, y=metric_var,
                        color=df_clean['target'].map(TARGET_MAP),
                        box=True, points="all",
                        color_discrete_map={'Sain': '#2ecc71', 'Malade': '#e74c3c'},
                        title=f"{metric_var} par {group_var} et statut")
        st.plotly_chart(fig, use_container_width=True)

#  PAGE 5 : MODÉLISATION 
elif page == " Modélisation ML":
    st.markdown('<div class="main-header"> Modélisation Machine Learning</div>', unsafe_allow_html=True)

    X = df_clean.drop('target', axis=1)
    y = df_clean['target']

    col1, col2, col3 = st.columns(3)
    with col1:
        test_size = st.slider("Taille du test (%)", 10, 40, 20) / 100
    with col2:
        random_state = st.number_input("Random state", value=42, step=1)
    with col3:
        scaling = st.checkbox("Normaliser ", value=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state), stratify=y
    )

    if scaling:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
    else:
        X_train_s, X_test_s = X_train.values, X_test.values

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "SVM (RBF)": SVC(probability=True, random_state=42),
    } 

    selected_models = st.multiselect("Modèles à entraîner", list(models.keys()),
                                     default=list(models.keys()))

    if st.button(" Lancer l'entraînement", type="primary"):
        results = []
        progress = st.progress(0)
        trained = {}
        for i, name in enumerate(selected_models):
            model = models[name]
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
            results.append({
                "Modèle": name,
                "Accuracy": accuracy_score(y_test, preds),
                "Precision": precision_score(y_test, preds),
                "Recall": recall_score(y_test, preds),
                "F1-Score": f1_score(y_test, preds),
            })
            trained[name] = (model, preds)
            progress.progress((i + 1) / len(selected_models))

        results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
        st.session_state['results_df'] = results_df
        st.session_state['trained'] = trained
        st.session_state['y_test'] = y_test
        st.session_state['X_test_s'] = X_test_s

    if 'results_df' in st.session_state:
        st.markdown("###  Comparaison des performances")
        st.dataframe(
            st.session_state['results_df'].style
            .background_gradient(cmap='Greens', subset=['Accuracy', 'Precision', 'Recall', 'F1-Score'])
            .format({'Accuracy': '{:.4f}', 'Precision': '{:.4f}',
                     'Recall': '{:.4f}', 'F1-Score': '{:.4f}'}),
            use_container_width=True, hide_index=True
        )

        fig = px.bar(st.session_state['results_df'].melt(id_vars='Modèle'),
                     x='Modèle', y='value', color='variable', barmode='group',
                     title="Comparaison visuelle des métriques",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

        # Détail d'un modèle
        st.markdown("###  Détails d'un modèle")
        sel = st.selectbox("Sélectionner un modèle", list(st.session_state['trained'].keys()))
        model, preds = st.session_state['trained'][sel]
        y_test = st.session_state['y_test']

        col1, col2 = st.columns(2)
        with col1:
            cm = confusion_matrix(y_test, preds)
            fig = px.imshow(cm, text_auto=True, aspect="auto",
                            x=['Sain (pred)', 'Malade (pred)'],
                            y=['Sain (réel)', 'Malade (réel)'],
                            color_continuous_scale='Reds',
                            title="Matrice de confusion")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(st.session_state['X_test_s'])[:, 1]
                fpr, tpr, _ = roc_curve(y_test, proba)
                roc_auc = auc(fpr, tpr)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f'ROC (AUC={roc_auc:.3f})',
                                         line=dict(color='#c81d25', width=3)))
                fig.add_trace(go.Scatter(x=[0,1], y=[0,1], name='Random',
                                         line=dict(dash='dash', color='gray')))
                fig.update_layout(title="Courbe ROC", xaxis_title="FPR", yaxis_title="TPR")
                st.plotly_chart(fig, use_container_width=True)

        # Feature importance
        if hasattr(model, 'feature_importances_'):
            fi = pd.DataFrame({'Feature': X.columns,
                              'Importance': model.feature_importances_}).sort_values('Importance')
            fig = px.bar(fi, x='Importance', y='Feature', orientation='h',
                         color='Importance', color_continuous_scale='Reds',
                         title="Importance des variables")
            st.plotly_chart(fig, use_container_width=True)

#  PAGE 6 : PRÉDICTION 
elif page == " Prédiction Patient":
    st.markdown('<div class="main-header"> Prédiction du Risque Cardiaque</div>', unsafe_allow_html=True)
    st.info("Renseignez les paramètres cliniques du patient ci-dessous pour estimer son risque.")

    # Entraînement du modèle final (Random Forest)
    @st.cache_resource
    def train_final_model():
        X = df_clean.drop('target', axis=1)
        y = df_clean['target']
        scaler = StandardScaler()
        X_s = scaler.fit_transform(X)
        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(X_s, y)
        return model, scaler, X.columns.tolist()

    model, scaler, feat_names = train_final_model()

    with st.form("patient_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.slider("Âge", 28, 80, 54)
            sex = st.radio("Sexe", [0, 1], format_func=lambda x: SEX_MAP[x])
            cp = st.selectbox("Type de douleur thoracique", [1, 2, 3, 4],
                              format_func=lambda x: CP_MAP[x])
            bp = st.slider("Tension artérielle au repos (mmHg)", 80, 200, 130)
        with col2:
            chol = st.slider("Cholestérol (mg/dl)", 100, 600, 240)
            fbs = st.radio("Glycémie à jeun > 120 mg/dl", [0, 1],
                           format_func=lambda x: FBS_MAP[x])
            ecg = st.selectbox("Résultats ECG au repos", [0, 1, 2],
                               format_func=lambda x: ECG_MAP[x])
            hr = st.slider("Fréquence cardiaque max", 60, 220, 150)
        with col3:
            exang = st.radio("Angine à l'effort", [0, 1],
                             format_func=lambda x: EXANG_MAP[x])
            oldpeak = st.slider("Oldpeak (dépression ST)", 0.0, 7.0, 1.0, 0.1)
            slope = st.selectbox("Pente ST", [0, 1, 2, 3],
                                 format_func=lambda x: SLOPE_MAP[x])

        submit = st.form_submit_button(" Prédire", type="primary", use_container_width=True)

    if submit:
        patient = np.array([[age, sex, cp, bp, chol, fbs, ecg, hr, exang, oldpeak, slope]])
        patient_s = scaler.transform(patient)
        pred = model.predict(patient_s)[0]
        proba = model.predict_proba(patient_s)[0]

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            if pred == 1:
                st.error(f"### ⚠️ Risque ÉLEVÉ de maladie cardiaque")
                st.markdown(f"Probabilité estimée : `{proba[1]*100:.1f}%`")
                st.markdown(" Une consultation cardiologique est fortement recommandée.")
            else:
                st.success(f"###  Risque FAIBLE de maladie cardiaque")
                st.markdown(f"Probabilité d'être sain : `{proba[0]*100:.1f}%`")
                st.markdown(" Continuez à entretenir un mode de vie sain.")

        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba[1] * 100,
                title={'text': "Probabilité de maladie (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#c81d25"},
                    'steps': [
                        {'range': [0, 33], 'color': "#d4f4dd"},
                        {'range': [33, 66], 'color': "#ffe5b4"},
                        {'range': [66, 100], 'color': "#ffb3b3"}
                    ],
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)

        # Résumé patient
        st.markdown("###  Résumé clinique")
        summary = pd.DataFrame({
            "Paramètre": ["Âge", "Sexe", "Douleur thoracique", "Tension", "Cholestérol",
                          "Glycémie à jeun", "ECG", "FC max", "Angine effort", "Oldpeak", "Pente ST"],
            "Valeur": [age, SEX_MAP[sex], CP_MAP[cp], f"{bp} mmHg", f"{chol} mg/dl",
                       FBS_MAP[fbs], ECG_MAP[ecg], hr, EXANG_MAP[exang], oldpeak, SLOPE_MAP[slope]]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

