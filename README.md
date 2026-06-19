# ViniFlow

ViniFlow est un projet MLOps de prédiction de la qualité d'un vin rouge. Il
entraîne un modèle de régression **ElasticNet** sur le jeu de données Wine
Quality et utilise **MLflow** pour suivre les hyperparamètres, les métriques et
les artefacts du modèle.

## Fonctionnalités

- entraînement reproductible d'un modèle ElasticNet ;
- suivi de `alpha`, `l1_ratio`, RMSE, MAE et R² avec MLflow ;
- signature et exemple d'entrée enregistrés avec le modèle ;
- exécution locale ou connexion à un serveur MLflow distant ;
- stockage des artefacts dans Amazon S3 lors d'un déploiement AWS.

## Architecture

```text
Wine Quality dataset -> app.py -> ElasticNet
                              -> MLflow Tracking Server
                                   |-- métadonnées : SQLite (démo) / PostgreSQL (production)
                                   `-- artefacts : stockage local / Amazon S3
```

## Installation locale

Prérequis : Python 3.10 ou plus récent et Git.

```bash
git clone https://github.com/dynivthuriaf/ViniFlow.git
cd ViniFlow
python -m venv .venv
```

Activez l'environnement virtuel :

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux ou macOS
source .venv/bin/activate
```

Installez ensuite les dépendances :

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Utilisation

### Option 1 : suivi MLflow local

Sans configuration supplémentaire, MLflow écrit les métadonnées dans la base
locale `mlflow.db` et les artefacts dans `mlruns/` :

```bash
python app.py
python app.py 0.2 0.8
mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Ouvrez ensuite <http://127.0.0.1:5000>.

### Option 2 : serveur MLflow local

Démarrez le serveur dans un premier terminal :

```bash
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Configurez le client dans un second terminal, puis lancez l'entraînement :

```powershell
# Windows PowerShell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
$env:MLFLOW_EXPERIMENT_NAME = "ViniFlow"
$env:MLFLOW_REGISTERED_MODEL_NAME = "ElasticNetWineModel"
python app.py 0.5 0.5
```

```bash
# Linux ou macOS
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export MLFLOW_EXPERIMENT_NAME=ViniFlow
export MLFLOW_REGISTERED_MODEL_NAME=ElasticNetWineModel
python app.py 0.5 0.5
```

Les deux arguments positionnels sont respectivement `alpha` et `l1_ratio`.

## Déploiement de MLflow sur AWS

Cette procédure convient à une démonstration sur une instance EC2. Pour un
service de production, placez MLflow derrière HTTPS et une authentification,
restreignez son accès réseau, et remplacez SQLite par PostgreSQL/RDS.

### 1. Préparer AWS

1. Créez un bucket S3 privé, par exemple `viniflow-mlflow-artifacts`.
2. Créez un rôle IAM EC2 autorisé à lire et écrire uniquement dans ce bucket,
   puis attachez-le à l'instance. N'enregistrez pas de clés AWS dans le dépôt.
3. Lancez une instance Ubuntu et autorisez SSH uniquement depuis votre adresse
   IP. Limitez également l'accès au port MLflow `5000` à votre IP, VPN ou réseau
   privé ; ne l'exposez pas à tout Internet.

### 2. Installer ViniFlow sur EC2

Connectez-vous à l'instance et exécutez :

```bash
sudo apt update
sudo apt install -y git python3-venv
git clone https://github.com/dynivthuriaf/ViniFlow.git
cd ViniFlow
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Démarrer le serveur de tracking

Remplacez le nom du bucket avant d'exécuter la commande :

```bash
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri sqlite:////home/ubuntu/ViniFlow/mlflow.db \
  --artifacts-destination s3://viniflow-mlflow-artifacts
```

Pour conserver le service après la fermeture de la session SSH, utilisez le
fichier systemd fourni dans [`deploy/viniflow-mlflow.service.example`](deploy/viniflow-mlflow.service.example).
Adaptez d'abord le nom du bucket dans ce fichier, puis installez le service :

```bash
sudo cp deploy/viniflow-mlflow.service.example /etc/systemd/system/viniflow-mlflow.service
sudo systemctl daemon-reload
sudo systemctl enable --now viniflow-mlflow
sudo systemctl status viniflow-mlflow
```

### 4. Envoyer une expérience vers AWS

Depuis la machine qui entraîne le modèle :

```bash
export MLFLOW_TRACKING_URI=http://ADRESSE_DU_SERVEUR:5000
export MLFLOW_EXPERIMENT_NAME=ViniFlow
export MLFLOW_REGISTERED_MODEL_NAME=ElasticNetWineModel
python app.py 0.5 0.5
```

Le client communique avec le serveur MLflow ; le rôle IAM de l'instance permet
au serveur d'enregistrer les artefacts dans S3.

## Variables de configuration

| Variable | Valeur par défaut | Rôle |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | adresse du serveur de tracking |
| `MLFLOW_EXPERIMENT_NAME` | `ViniFlow` | nom de l'expérience |
| `MLFLOW_REGISTERED_MODEL_NAME` | non défini | nom du modèle à enregistrer |

## Structure du projet

```text
.
|-- app.py
|-- deploy/
|   `-- viniflow-mlflow.service.example
|-- requirements.txt
`-- README.md
```

## Auteur

[@dynivthuriaf](https://github.com/dynivthuriaf)
