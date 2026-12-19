// TP6 - Pipeline Jenkins équivalent au workflow GitHub Actions.
// Déclenché par le webhook GitHub (Payload URL : http://<jenkins>/github-webhook/).
// Identifiant Jenkins requis : "ghcr-credentials" (utilisateur GitHub + jeton PAT write:packages).
pipeline {
    agent any

    triggers {
        githubPush()
    }

    options {
        timestamps()
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '10'))
    }

    environment {
        GHCR_OWNER = 'votre-compte-github'   // à adapter (en minuscules)
        IMAGE      = "ghcr.io/${GHCR_OWNER}/rendement-olives-api"
        TAG        = "sha-${env.GIT_COMMIT ? env.GIT_COMMIT.take(7) : 'local'}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Installation') {
            steps {
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements-dev.txt
                '''
            }
        }

        stage('Entraînement') {
            steps {
                sh '. venv/bin/activate && python ci/entrainer_ci.py --seuil-r2 0.80'
            }
        }

        stage('Tests') {
            steps {
                sh '. venv/bin/activate && pytest -v --junitxml=rapport-tests.xml'
            }
            post {
                always {
                    junit 'rapport-tests.xml'
                }
            }
        }

        stage('Image Docker') {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE:$TAG .'
            }
        }

        stage('Publication GHCR') {
            when {
                branch 'develop'
            }
            steps {
                withCredentials([usernamePassword(credentialsId: 'ghcr-credentials',
                                                  usernameVariable: 'GHCR_USER',
                                                  passwordVariable: 'GHCR_TOKEN')]) {
                    sh '''
                        echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin
                        docker tag $IMAGE:$TAG $IMAGE:latest
                        docker push $IMAGE:$TAG
                        docker push $IMAGE:latest
                    '''
                }
            }
        }
    }

    post {
        always {
            sh 'docker logout ghcr.io || true'
            cleanWs()
        }
    }
}
