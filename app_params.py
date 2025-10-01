import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

# Titre de l'application
st.title("Détection d'anomalies comptables avec IA")

# Upload du fichier CSV
uploaded_file = st.file_uploader("Importer un fichier CSV", type="csv")

# Traitement si un fichier est chargé
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("Données chargées :", df.head())

    # Vérification des colonnes requises
    required_columns = ["Montant", "Compte_debite", "Compte_credite", "Fournisseur"]
    if all(col in df.columns for col in required_columns):
        
        # Préparation des données pour le modèle
        # Encodage des colonnes catégorielles (comptes, fournisseurs) en valeurs numériques
        df_encoded = df.copy()
        for col in ["Compte_debite", "Compte_credite", "Fournisseur"]:
            df_encoded[col] = df_encoded[col].astype(str)  # Assure que tout est string
            df_encoded[col] = df_encoded[col].astype("category").cat.codes

        # Sélection des variables pour la détection d'anomalies
        features = ["Montant", "Compte_debite", "Compte_credite", "Fournisseur"]
        
        # Création du modèle Isolation Forest
        model = IsolationForest(contamination=0.1, random_state=42)
        df["Anomaly"] = model.fit_predict(df_encoded[features])
        df["Anomaly_Label"] = df["Anomaly"].map({1: "Normal", -1: "Anomalie"})

        # Affichage des résultats
        st.write("Résultat de la détection :")
        st.dataframe(df[["Date", "Libelle", "Montant", "Compte_debite", "Compte_credite", "Fournisseur", "Anomaly_Label"]])

        # Bouton de téléchargement
        st.download_button(
            "Télécharger les résultats",
            df.to_csv(index=False),
            "resultats_anomalies.csv",
            "text/csv"
        )

    else:
        st.warning(f"Les colonnes suivantes sont requises : {', '.join(required_columns)}")
