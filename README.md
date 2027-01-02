# Diabetes Risk Prediction — Projet MLOps

Classification binaire (0 : risque non détecté, 1 : risque détecté) sur le dataset Pima Indians Diabetes.
**Ce n'est pas un diagnostic médical.** Les données concernent uniquement des femmes Pima de 21 ans et plus.

## Chaîne

    Données -> Suivi MLflow -> Registry + API -> Docker -> CI/CD -> Kubernetes (bonus)

## Démarrage

    python -m venv venv
    venv\Scripts\activate            # Linux/macOS : source venv/bin/activate
    pip install -r requirements-dev.txt
    python ci/entrainer_ci.py        # entraîne, enregistre, exporte
    pytest -q
    docker compose -f docker/docker-compose.yml up --build

API : http://localhost:8000 (docs : /docs) — MLflow : http://localhost:5000

## Répartition

| Membre | Branches |
|---|---|
| Étudiant A | projet-git, projet-modele, projet-mlflow, projet-jenkins, projet-k8s |
| Étudiant B | projet-api, projet-docker, projet-cicd |

## Image GHCR

    docker run -p 8000:8000 ghcr.io/abdenefaa-amine-moussa/diabetes-risk-mlops:latest

## Jenkins

Un push sur GitHub declenche le pipeline Jenkins par webhook.

Démonstration de la chaîne CI/CD.
