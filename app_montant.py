# Importation des bibliothèques nécessaires
import streamlit as st              # Pour créer l'interface web
import pandas as pd                # Pour la manipulation de données tabulaires
from sklearn.ensemble import IsolationForest  # Algorithme de détection d’anomalies

# Titre affiché en haut de la page Streamlit
st.title("Détection d'anomalies comptables avec IA")

# Widget pour uploader un fichier CSV (journal comptable)
uploaded_file = st.file_uploader("Importer un fichier CSV", type="csv")

# Si un fichier est uploadé par l'utilisateur
if uploaded_file:
    # Lecture du fichier CSV dans un DataFrame pandas
    df = pd.read_csv(uploaded_file)

    # Affichage des premières lignes pour vérification
    st.write("Données chargées :", df.head())

    # Vérification que la colonne "Montant" existe (car on l'utilise pour l'analyse)
    if "Montant" in df.columns:
        # Création du modèle Isolation Forest pour détecter les anomalies
        model = IsolationForest(contamination=0.1, random_state=42)

        # Entraînement du modèle sur la colonne "Montant" uniquement
        df["Anomaly"] = model.fit_predict(df[["Montant"]])

        # Remappage des résultats : 1 = normal, -1 = anomalie
        df["Anomaly_Label"] = df["Anomaly"].map({1: "Normal", -1: "Anomalie"})

        # Affichage des résultats dans l’interface
        st.write("Résultat de la détection :")
        st.dataframe(df[["Date", "Libelle", "Montant", "Anomaly_Label"]])

        # Bouton pour télécharger les résultats (fichier CSV modifié)
        st.download_button(
            "Télécharger les résultats",                  # Texte du bouton
            df.to_csv(index=False),                      # Contenu du fichier à télécharger
            "resultats_anomalies.csv",                   # Nom du fichier de sortie
            "text/csv"                                   # Type MIME
        )
    else:
        # Message d’erreur si la colonne "Montant" est absente
        st.warning("La colonne 'Montant' est requise.")
