import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration générale
st.set_page_config(page_title="Détection d'anomalies comptables", layout="wide")
st.title("Détection d'anomalies comptables avec IA")

# Explication pour utilisateurs non techniques
st.markdown("""
Bienvenue dans cet outil de **détection d'anomalies comptables** assisté par intelligence artificielle.

👉 Il permet d'analyser vos **écritures comptables** à partir d'un fichier CSV (ou Excel converti).

L'IA identifie :
- des **doublons** ou montants incohérents
- des **écritures inhabituelles** selon les montants, comptes ou fournisseurs
- ce qui semble normal

**Comment l'utiliser :**
1. Importez un fichier CSV avec au minimum les colonnes suivantes : `Montant`, `Compte_debite`, `Compte_credite`, `Fournisseur`
2. L’IA analyse automatiquement vos données
3. Vous obtenez un tableau + graphique avec les écritures "Normales" ou "Anormales"
""")

# Upload du fichier CSV
uploaded_file = st.file_uploader("Importer un fichier CSV", type="csv")

# Traitement si fichier importé
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Données chargées")
    st.dataframe(df.head())

    required_columns = ["Montant", "Compte_debite", "Compte_credite", "Fournisseur"]
    if all(col in df.columns for col in required_columns):
        
        # Encodage des colonnes catégorielles
        df_encoded = df.copy()
        for col in ["Compte_debite", "Compte_credite", "Fournisseur"]:
            df_encoded[col] = df_encoded[col].astype(str).astype("category").cat.codes

        # Sélection des variables pour le modèle
        features = ["Montant", "Compte_debite", "Compte_credite", "Fournisseur"]

        # Détection d'anomalies
        model = IsolationForest(contamination=0.1, random_state=42)
        df["Anomaly"] = model.fit_predict(df_encoded[features])
        df["Anomaly_Label"] = df["Anomaly"].map({1: "Normal", -1: "Anomalie"})

        # Résultats
        st.subheader("Résultat de la détection")
        st.dataframe(df[["Date", "Libelle", "Montant", "Compte_debite", "Compte_credite", "Fournisseur", "Anomaly_Label"]])

        # Visualisation
        st.subheader("Visualisation des anomalies")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Répartition Normal / Anomalie")
            fig1, ax1 = plt.subplots()
            sns.countplot(data=df, x="Anomaly_Label", palette="Set2", ax=ax1)
            ax1.set_title("Nombre d'écritures normales vs anomalies")
            st.pyplot(fig1)

        with col2:
            st.markdown("#### Montant vs Fournisseur (couleur = anomalie)")
            fig2, ax2 = plt.subplots()
            sns.scatterplot(
                data=df,
                x="Fournisseur",
                y="Montant",
                hue="Anomaly_Label",
                palette={"Normal": "green", "Anomalie": "red"},
                ax=ax2
            )
            ax2.set_title("Visualisation des écritures par fournisseur")
            ax2.tick_params(axis='x', rotation=45)
            st.pyplot(fig2)

        # Télécharger les résultats
        st.download_button(
            "Télécharger les résultats annotés",
            df.to_csv(index=False),
            "resultats_anomalies.csv",
            "text/csv"
        )

    else:
        st.error(f"Les colonnes suivantes sont requises : {', '.join(required_columns)}")
